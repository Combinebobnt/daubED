"""The console session, headless: one undo entry per statement, a failing or
cancelled statement rolling back only itself, one rebound `daub` for the
whole session, and the REPL's compile decision.

Indexed fixtures put the transparent index at 5, not 0, so a blank written
as zeros would show up as a change rather than passing as transparent."""

import builtins
import gc

import numpy as np
import pytest

from daubed import scripting
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history.group import GroupItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter
from daubed.script_console import (
    CONSOLE_LABEL_CHARS,
    EXEC,
    INCOMPLETE,
    SINGLE,
    ConsoleSession,
    classify,
    first_line,
)

TRANSPARENT = 5
INVERT = 'daub.run_operation("invert")'


def _palette() -> Palette:
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 1] = 255 - np.arange(16) * 16
    entries[:, 2] = (np.arange(16) * 37) % 256
    entries[:, 3] = 255
    entries[TRANSPARENT, 3] = 0
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


def indexed(w: int = 8, h: int = 6) -> Document:
    pixels = (np.arange(w * h).reshape(h, w) % 16).astype(np.uint8)
    pixels[pixels == TRANSPARENT] = 0
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(),
    )


def _pixels(document) -> tuple:
    """Pixels and palette: Invert on an indexed image edits the palette."""
    return document.layers[0].pixels.tobytes(), document.palette.entries.tobytes()


def _run(session, source, *documents, active=None, progress=None):
    kwargs = {} if progress is None else {"progress": progress}
    document = active if active is not None else (documents[0] if documents else None)
    return session.run(source, list(documents), document, **kwargs)


# Control: reverted by dropping the fold in `execute` (no `group_since`);
# the items stay ungrouped and this goes red.
def test_each_statement_folds_into_its_own_entry():
    document = indexed()
    session = ConsoleSession()
    start = _pixels(document)

    first = _run(session, INVERT, document)
    after_first = _pixels(document)
    second = _run(session, f"x = 1; {INVERT}", document)

    assert first.ok and second.ok
    assert first.changed == (document,) and second.changed == (document,)
    items = document.history.undo_items()
    assert [type(item) for item in items] == [GroupItem, GroupItem]
    assert [item.description for item in items] == [
        f'Console "{INVERT}"',
        f'Console "x = 1; {INVERT}"',
    ]
    assert after_first != start and _pixels(document) == start

    document.history.undo(document)
    assert _pixels(document) == after_first


# Control: reverted by rolling back to the session's first mark rather than
# the statement's; statement 1's group and pixels go too and this goes red.
def test_a_failing_statement_rolls_back_only_itself():
    document = indexed()
    session = ConsoleSession()
    assert _run(session, INVERT, document).ok
    after_first = _pixels(document)
    (group,) = document.history.undo_items()

    outcome = _run(
        session,
        f"kept = 7\n{INVERT}\nraise RuntimeError('boom')\n",
        document,
    )

    assert outcome.error == "RuntimeError: boom"
    assert outcome.rolled_back == (document,)
    assert document.history.undo_items() == (group,)
    assert _pixels(document) == after_first
    assert session.namespace["kept"] == 7


# Control: reverted by building a fresh `ScriptContext` per statement; the
# stored `d` then points at a context that is not running and this goes red.
def test_a_stored_daub_handle_keeps_working_on_a_later_document():
    first = indexed()
    session = ConsoleSession()
    assert _run(session, "d = daub", first).ok

    later = indexed()
    start = _pixels(later)
    outcome = _run(session, 'd.run_operation("invert", document=daub.documents[1])', first, later)

    assert outcome.ok, outcome.detail
    assert outcome.changed == (later,)
    (group,) = later.history.undo_items()
    assert isinstance(group, GroupItem)
    assert _pixels(later) != start


def test_daub_document_follows_the_active_document_per_statement():
    one, two = indexed(), indexed()
    session = ConsoleSession()

    assert _run(session, "seen = daub.document", one, two, active=one).ok
    assert session.namespace["seen"] is one
    assert _run(session, "seen = daub.document", one, two, active=two).ok
    assert session.namespace["seen"] is two


def test_a_document_no_longer_open_is_refused():
    held, other = indexed(), indexed()
    session = ConsoleSession()
    assert _run(session, "held = daub.document", held).ok

    outcome = _run(session, 'daub.run_operation("invert", document=held)', other)

    assert outcome.error.startswith("ScriptError: that document is not open")
    assert held.history.undo_items() == ()


ACTING_CALLS = {
    "run_operation": "d.run_operation('invert')",
    "edit_pixels": "d.edit_pixels().__enter__()",
    "progress": "d.progress(1, 2)",
    "open_path": "d.open_path('a.png')",
    "open_document": "d.open_document(None)",
}


# Control: reverted by removing the `_running` check from any one of the five
# methods; that method's case accepts the call and goes red.
@pytest.mark.parametrize("method", sorted(ACTING_CALLS))
def test_daub_refuses_to_act_between_statements(method):
    document = indexed()
    session = ConsoleSession(opener=object())
    assert _run(session, f"d = daub\nlater = lambda: {ACTING_CALLS[method]}", document).ok

    with pytest.raises(scripting.ScriptError) as raised:
        session.namespace["later"]()

    assert str(raised.value) == "daub is only usable while a console statement runs"
    assert document.history.undo_items() == ()


# Control: reverted by dropping the release after a statement; the context
# still holds the document and this goes red.
def test_daub_lets_go_of_the_documents_between_statements():
    document = indexed()
    session = ConsoleSession()
    assert _run(session, "x = 1", document).ok
    assert session.context.document is None
    assert session.context.documents == ()
    assert session.context._marks == {}


# Control: reverted by restoring a block's edit whether or not its run still
# owns it; finalising the suspended generator then rewinds to its block's
# mark, undoing a later statement's entry, and this goes red.
def test_a_generator_left_inside_edit_pixels_cannot_reach_the_history():
    document = indexed()
    session = ConsoleSession()
    assert _run(session, INVERT, document).ok
    assert _run(session, f"x = 1; {INVERT}", document).ok
    kept = document.history.undo_items()
    state = _pixels(document)
    assert _run(
        session, "def g():\n    with daub.edit_pixels() as px:\n        yield px\n", document
    ).ok

    left = _run(session, "it = g()\npx = next(it)\npx[0, 0] = 9\n", document)

    assert left.error.startswith("ScriptError: an edit_pixels block was still open")
    assert document.history.undo_items() == kept and _pixels(document) == state
    # Not stuck: a later block opens, and a later statement folds as usual.
    assert _run(session, "with daub.edit_pixels() as q: q[0, 1] = 9\n", document).ok
    assert _run(session, INVERT, document).ok
    after = document.history.undo_items()
    assert len(after) == len(kept) + 2

    session.namespace.clear()
    gc.collect()
    assert document.history.undo_items() == after


def test_resuming_a_left_open_block_later_is_refused():
    document = indexed()
    session = ConsoleSession()
    assert _run(
        session, "def g():\n    with daub.edit_pixels() as px:\n        yield px\n", document
    ).ok
    assert not _run(session, "it = g()\nnext(it)\n", document).ok

    resumed = _run(session, "next(it)", document)

    assert resumed.error == (
        "ScriptError: an edit_pixels block cannot outlive the statement that opened it"
    )
    assert document.history.undo_items() == ()


def test_input_reads_nothing_rather_than_the_terminal():
    outcome = _run(ConsoleSession(), "input()")
    assert outcome.error == "EOFError: EOF when reading a line"


def test_a_comment_runs_nothing():
    document = indexed()
    outcome = _run(ConsoleSession(), "# just a note", document)
    assert outcome.ok and outcome.output == "" and outcome.changed == ()


def test_classify_is_the_repl_decision():
    # `1 +` is a SyntaxError in Python's own REPL too: only an open bracket
    # or a block asks for more lines.
    assert classify("(1 +") == INCOMPLETE
    assert classify("for i in x:") == INCOMPLETE
    assert classify("for i in x:\n    pass") == INCOMPLETE
    assert classify("for i in x:\n    pass\n") == SINGLE
    assert classify("1 + 1") == SINGLE
    assert classify("a = 1\nb = 2") == EXEC
    assert classify("1 $ 2") == EXEC


def test_an_expression_echoes_and_a_paste_does_not():
    session = ConsoleSession()
    assert _run(session, "1 + 1").output == "2\n"
    assert _run(session, "None").output == ""
    assert _run(session, "a = 1\nb = 2\na + b").output == ""
    assert session.namespace["b"] == 2


def test_the_last_value_stays_in_the_session_not_in_builtins():
    session = ConsoleSession()
    sentinel = object()
    builtins_had = getattr(builtins, "_", sentinel)
    session.namespace["thing"] = "kept"

    assert _run(session, "thing").output == "'kept'\n"

    assert session.namespace["_"] == "kept"
    assert getattr(builtins, "_", sentinel) is builtins_had


def test_a_syntax_error_is_reported_as_a_failure():
    outcome = _run(ConsoleSession(), "1 $ 2")
    assert outcome.error.startswith("SyntaxError")
    assert not outcome.ok


# Control: reverted by folding a cancelled statement instead of rolling it
# back; statement 2's edit survives and this goes red.
def test_a_cancel_rolls_back_only_that_statement():
    document = indexed()
    session = ConsoleSession()
    assert _run(session, INVERT, document).ok
    after_first = _pixels(document)
    (group,) = document.history.undo_items()

    outcome = _run(
        session,
        f"{INVERT}\ndaub.progress(1, 2)\n",
        document,
        progress=CancelAfter(1),
    )

    assert outcome.cancelled and outcome.error == ""
    assert document.history.undo_items() == (group,)
    assert _pixels(document) == after_first


def test_the_status_line_names_the_console_entry():
    document = indexed()
    outcome = _run(ConsoleSession(), INVERT, document)
    short, lines = scripting.summarise(outcome, lambda doc: "a.png")
    assert short == f'Console "{INVERT}" changed 1 image'
    assert lines == []


def test_the_label_is_the_first_line_elided():
    assert first_line("\n   x = 1  \ny = 2") == "x = 1"
    long = "y = " + "1 + " * 30
    label = first_line(long)
    assert len(label) == CONSOLE_LABEL_CHARS
    assert label.endswith("\u2026")


def test_a_traceback_starts_at_the_console_frame():
    outcome = ConsoleSession().run("def f():\n    1/0\n\nf()\n", [], None)
    assert outcome.detail == (
        "Traceback (most recent call last):\n"
        '  File "<console>", line 4, in <module>\n'
        '  File "<console>", line 2, in f\n'
        "ZeroDivisionError: division by zero"
    )


def test_a_syntax_error_keeps_its_caret():
    outcome = ConsoleSession().run("1 $ 2", [], None)
    assert "scripting.py" not in outcome.detail
    assert outcome.detail.startswith(
        'Traceback (most recent call last):\n  File "<console>", line 1'
    )
    assert "\n    1 $ 2\n      ^\n" in outcome.detail
    assert outcome.detail.endswith("SyntaxError: invalid syntax")
