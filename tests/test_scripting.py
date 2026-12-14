"""The script runner and its `daub` API, headless: one undo per document,
rollback on failure and cancel, recorded pixel writes, and discovery.

Indexed fixtures put the transparent index at 5, not 0, so a blank written
as zeros would show up as a change rather than passing as transparent."""

import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from daubed import preset_store, scripting
from daubed.addons import user_data_dir
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.history.group import GroupItem
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import Layer, PixelKind
from daubed.core.metallize import MATERIALS
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter
from daubed.ops import OPERATIONS
from daubed.scripting import (
    ScriptContext,
    ScriptEntry,
    ScriptError,
    discover_scripts,
    run_script,
    script_root,
)
from tests.ops_fixtures import rgba_doc

TRANSPARENT = 5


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


def _state(document):
    palette = document.palette
    return (
        tuple((layer.pixels.shape, layer.pixels.tobytes()) for layer in document.layers),
        None if palette is None else palette.entries.tobytes(),
    )


def _run(source: str, ctx: ScriptContext, title: str = "T"):
    entry = ScriptEntry("t", title, Path("t.py"))
    return run_script(entry, textwrap.dedent(source).encode("utf-8"), ctx)


def _ctx(*documents, **kwargs) -> ScriptContext:
    return ScriptContext(documents, documents[0] if documents else None, **kwargs)


class FakeOpener:
    """Adopts documents the way the window does, including the load-time
    item a lump's palette pushes on adoption, and marks the result clean, as
    a fresh open is."""

    def __init__(self, files=None, load_item: bool = True):
        self.files = dict(files or {})
        self.load_item = load_item
        self.open: list = []

    def _adopt(self, document):
        if self.load_item:
            commands.set_layer_field(
                document, 0, "name", "Loaded", description="Load Palette"
            )
        document.history.mark_clean()
        self.open.append(document)
        return document

    def open_path(self, path):
        document = self.files.get(Path(path).name)
        if document is None:
            return None
        if any(entry is document for entry in self.open):
            return document
        return self._adopt(document)

    def open_document(self, document):
        if any(entry is document for entry in self.open):
            raise ValueError("that document is already open")
        return self._adopt(document)


# One undo per document.


# Control: reverted by dropping the `group_since` call on success; this goes red.
def test_a_run_is_one_undo_entry_that_undoes_and_redoes_the_whole_run():
    document = indexed()
    before = _state(document)

    outcome = _run(
        """
        daub.run_operation("invert")
        daub.run_operation("brightness_contrast", brightness=40)
        with daub.edit_pixels() as pixels:
            pixels[0, :] = 5
        """,
        _ctx(document),
    )

    assert outcome.ok, outcome.detail
    assert outcome.changed == (document,)
    (item,) = document.history.undo_items()
    assert isinstance(item, GroupItem)
    assert item.description == 'Script "T"'
    after = _state(document)
    assert after != before
    document.history.undo(document)
    assert _state(document) == before
    document.history.redo(document)
    assert _state(document) == after


def test_a_run_that_changes_nothing_pushes_nothing():
    document = indexed()
    commands.set_layer_field(document, 0, "name", "A")
    items = document.history.undo_items()

    outcome = _run(
        """
        with daub.edit_pixels():
            pass
        daub.run_operation("brightness_contrast")
        """,
        _ctx(document),
    )

    assert outcome.ok and outcome.changed == ()
    assert document.history.undo_items() == items


# Control: reverted by rolling back every document unconditionally, ignoring
# whether its history moved; this goes red on the failed run.
@pytest.mark.parametrize("fails", [False, True])
def test_an_untouched_document_keeps_its_undo_and_redo(fails):
    edited, untouched = indexed(), indexed()
    commands.set_layer_field(untouched, 0, "name", "A")
    commands.set_layer_field(untouched, 0, "name", "B")
    untouched.history.undo(untouched)
    undo, redo = untouched.history.undo_items(), untouched.history.redo_items()
    assert redo

    outcome = _run(
        f"""
        daub.run_operation("invert")
        {"raise RuntimeError('boom')" if fails else ""}
        """,
        _ctx(edited, untouched),
    )

    assert outcome.ok is not fails
    assert untouched.history.undo_items() == undo
    assert untouched.history.redo_items() == redo


# Rollback.


# Control: reverted by returning before `_roll_back_run` on failure; this goes red.
def test_a_raise_rolls_every_changed_document_back():
    first, second = indexed(), rgba_doc()
    commands.set_layer_field(first, 0, "name", "A")
    first_items = first.history.undo_items()
    before = (_state(first), _state(second))

    outcome = _run(
        """
        daub.run_operation("invert")
        daub.run_operation("invert", document=daub.documents[1])
        with daub.edit_pixels() as pixels:
            pixels[:] = 5
        raise RuntimeError("boom")
        """,
        _ctx(first, second),
    )

    assert not outcome.ok
    assert outcome.error == "RuntimeError: boom"
    assert "RuntimeError: boom" in outcome.detail
    assert set(map(id, outcome.rolled_back)) == {id(first), id(second)}
    assert outcome.incomplete == ()
    assert (_state(first), _state(second)) == before
    assert first.history.undo_items() == first_items
    assert second.history.undo_items() == ()
    assert not first.history.redo_items() and not second.history.redo_items()


@pytest.mark.parametrize("raising", ["raise SystemExit(3)", "import sys; sys.exit()"])
def test_system_exit_fails_the_run_and_rolls_back(raising):
    document = indexed()
    before = _state(document)

    outcome = _run(f'daub.run_operation("invert")\n{raising}\n', _ctx(document))

    assert outcome.error.startswith("SystemExit")
    assert _state(document) == before


def test_a_syntax_error_fails_without_touching_anything():
    document = indexed()
    outcome = _run("def (:\n", _ctx(document))
    assert outcome.error.startswith("SyntaxError")
    assert outcome.rolled_back == ()


def test_keyboard_interrupt_rolls_back_and_propagates():
    document = indexed()
    before = _state(document)

    with pytest.raises(KeyboardInterrupt):
        _run('daub.run_operation("invert")\nraise KeyboardInterrupt\n', _ctx(document))

    assert _state(document) == before
    assert document.history.undo_items() == ()


# Control: reverted by keeping the cancelled run's edits (folding instead of
# rolling back on `Cancelled`); this goes red.
def test_a_cancel_rolls_back():
    document = indexed()
    before = _state(document)

    outcome = _run(
        """
        for step in range(10):
            with daub.edit_pixels() as pixels:
                pixels[0, step % 8] = 5
            daub.progress(step, 10)
        """,
        _ctx(document, progress=CancelAfter(3)),
    )

    assert outcome.cancelled and not outcome.ok and outcome.error == ""
    assert _state(document) == before
    assert document.history.undo_items() == ()


# Control: reverted by skipping the mark-present check in `_rewind` and the
# content check after it; this goes red.
def test_an_evicted_mark_is_reported_and_never_raises():
    """A tiny byte budget evicts the run-start mark part way through the
    loop, so the rollback cannot reach where the run began. Small layers on
    purpose: the budget is what is small, never the allocation."""
    document = indexed()
    document.history = HistoryStack(max_bytes=64)
    commands.set_layer_field(document, 0, "name", "A")
    mark = document.history.undo_items()[-1]

    outcome = _run(
        """
        for step in range(40):
            with daub.edit_pixels() as pixels:
                pixels[step % 6, :] = (step % 4) + 6
        raise RuntimeError("late")
        """,
        _ctx(document),
    )

    assert mark not in document.history.undo_items()
    assert outcome.error == "RuntimeError: late"
    assert outcome.incomplete == (document,)


def test_an_evicted_mark_is_reported_on_an_empty_start_too():
    document = indexed()
    document.history = HistoryStack(max_bytes=64)
    outcome = _run(
        """
        for step in range(40):
            with daub.edit_pixels() as pixels:
                pixels[step % 6, :] = (step % 4) + 6
        raise RuntimeError("late")
        """,
        _ctx(document),
    )
    assert outcome.incomplete == (document,)
    # Undoing all that is left lands back on the empty start, but this is an
    # incomplete rollback, not a change made outside undo. Control: reverted
    # by no longer leaving the incomplete documents out of `bypassed`; this
    # goes red.
    assert outcome.bypassed == ()


def test_a_failed_undo_is_reported_and_never_raises(monkeypatch):
    from daubed.core.history import HistoryError

    document = indexed()

    def broken_undo(self, doc):
        raise HistoryError("cannot replay")

    monkeypatch.setattr(HistoryStack, "undo", broken_undo)
    outcome = _run('daub.run_operation("invert")\nraise RuntimeError("boom")\n', _ctx(document))

    assert outcome.error == "RuntimeError: boom"
    assert outcome.incomplete == (document,)


# edit_pixels.


def test_edit_pixels_records_a_diff_for_a_small_change():
    document = indexed(w=64, h=64)

    outcome = _run(
        """
        with daub.edit_pixels() as pixels:
            pixels[3:5, 7:9] = 5
        """,
        _ctx(document),
    )

    assert outcome.ok
    (group,) = document.history.undo_items()
    (item,) = group.items
    assert isinstance(item, PixelDiffItem)
    assert (item.bounds.x, item.bounds.y, item.bounds.w, item.bounds.h) == (7, 3, 2, 2)
    assert (document.layers[0].pixels[3:5, 7:9] == TRANSPARENT).all()


# Control: reverted by removing the restore in `_restore_edit`; this goes red.
def test_a_raise_inside_edit_pixels_restores_the_pixels():
    document = indexed()
    before = _state(document)

    outcome = _run(
        """
        try:
            with daub.edit_pixels() as pixels:
                pixels[:] = 5
                raise ValueError("inside")
        except ValueError:
            pass
        """,
        _ctx(document),
    )

    assert outcome.ok and outcome.changed == ()
    assert _state(document) == before


# Control: reverted by removing the restore in `_restore_edit`; this goes red.
def test_recording_inside_edit_pixels_is_refused_and_everything_goes_back():
    """The operation's item captured the unrecorded write as its starting
    point, so undoing it alone would land on the write, not on the start."""
    document = rgba_doc()
    before = _state(document)

    outcome = _run(
        """
        with daub.edit_pixels() as pixels:
            pixels[:, :, :3] = 9
            daub.run_operation("invert")
            daub.commands.add_layer(daub.document, daub.document.blank_layer())
        """,
        _ctx(document),
    )

    assert outcome.error.startswith("ScriptError: something was recorded inside edit_pixels")
    assert len(document.layers) == 1
    assert _state(document) == before
    assert document.history.undo_items() == ()


def test_a_caught_refusal_inside_edit_pixels_leaves_a_consistent_document():
    document = rgba_doc()
    before = _state(document)

    outcome = _run(
        """
        try:
            with daub.edit_pixels() as pixels:
                pixels[:, :, :3] = 9
                daub.run_operation("invert")
        except daub.ScriptError:
            pass
        """,
        _ctx(document),
    )

    assert outcome.ok and outcome.changed == ()
    assert _state(document) == before
    assert document.history.undo_items() == ()
    assert document.history.redo_items() == ()


@pytest.mark.parametrize(
    "setup, body, message",
    [
        ("daub.document.layers[0].set_locked(True)", "pass", "is locked"),
        ("daub.document.layers[0].set_visible(False)", "pass", "is hidden"),
        (
            "",
            "with daub.edit_pixels():\n            pass",
            "cannot nest",
        ),
        ("", "daub.document.layers[0].pixels = pixels.copy()", "replaced"),
        ("", "pixels.shape = (pixels.size,)", "reshaped or retyped"),
    ],
)
def test_edit_pixels_refusals(setup, body, message):
    document = indexed()
    source = f"""
{setup}
try:
    with daub.edit_pixels() as pixels:
        pixels[0, 0] = 5
        {body}
except daub.ScriptError as error:
    print("refused:", error)
"""
    before_layer = _state(document)

    outcome = run_script(ScriptEntry("t", "T", Path("t.py")), source.encode(), _ctx(document))

    assert outcome.ok, outcome.detail
    assert message in outcome.output
    if not setup:
        assert _state(document) == before_layer
        assert document.layers[0].pixels.shape == (6, 8)


def test_edit_pixels_takes_a_layer_or_an_index():
    document = indexed()
    commands.add_layer(document, document.blank_layer())
    document.history.clear()

    outcome = _run(
        """
        with daub.edit_pixels(0) as pixels:
            pixels[0, 0] = 9
        with daub.edit_pixels(daub.document.layers[1]) as pixels:
            pixels[0, 0] = 10
        try:
            with daub.edit_pixels(7):
                pass
        except daub.ScriptError:
            print("index refused")
        """,
        _ctx(document),
    )

    assert outcome.ok, outcome.detail
    assert document.layers[0].pixels[0, 0] == 9
    assert document.layers[1].pixels[0, 0] == 10
    assert "index refused" in outcome.output


# Script-opened documents.


# Control: reverted by marking an adopted document with None rather than its
# top item; this goes red.
@pytest.mark.parametrize("call", ["daub.open_document(BUILT)", 'daub.open_path("x.png")'])
def test_a_script_opened_document_keeps_its_load_item_outside_the_run(call):
    opener = FakeOpener()
    opener.files["x.png"] = None

    def stage(built):
        opener.files["x.png"] = built

    built, _active, outcome = _build_and_open(
        opener,
        f"""
        doc = {call}
        assert doc is BUILT
        daub.run_operation("invert", document=doc)
        """,
        before_run=stage,
    )
    opened = built

    assert outcome.ok, outcome.detail
    assert outcome.opened == (opened,)
    assert outcome.changed == (opened,)
    load_item, group = opened.history.undo_items()
    assert load_item.description == "Load Palette"
    assert isinstance(group, GroupItem)
    opened.history.undo(opened)
    assert opened.history.is_clean
    assert not opened.history.permanently_dirty


def _build_and_open(opener, source, active=None, before_run=None):
    """Run `source` with `BUILT`, a fresh document, in its namespace through
    a context whose opener is `opener`."""
    built = indexed()
    if before_run is not None:
        before_run(built)
    active = active or indexed()
    ctx = ScriptContext([active], active, opener=opener)
    prelude = "BUILT = daub._test_built\n"
    ctx._test_built = built
    outcome = run_script(
        ScriptEntry("t", "T", Path("t.py")), (prelude + textwrap.dedent(source)).encode(), ctx
    )
    return built, active, outcome


def test_a_failed_run_rolls_a_script_opened_document_back_to_adoption():
    opener = FakeOpener()
    built, active, outcome = _build_and_open(
        opener,
        """
        doc = daub.open_document(BUILT)
        daub.run_operation("invert", document=doc)
        daub.run_operation("invert")
        raise RuntimeError("boom")
        """,
    )

    assert outcome.error == "RuntimeError: boom"
    assert outcome.opened == (built,)
    (load_item,) = built.history.undo_items()
    assert load_item.description == "Load Palette"
    assert built.history.is_clean
    assert active.history.undo_items() == ()


def test_reopening_an_open_document_keeps_its_run_start_mark():
    active = indexed()
    commands.set_layer_field(active, 0, "name", "A")
    mark = active.history.undo_items()[-1]
    opener = FakeOpener({"a.png": active})
    opener.open.append(active)

    outcome = run_script(
        ScriptEntry("t", "T", Path("t.py")),
        b'daub.run_operation("invert")\nassert daub.open_path("a.png") is daub.document\n',
        ScriptContext([active], active, opener=opener),
    )

    assert outcome.ok and outcome.opened == ()
    first, group = active.history.undo_items()
    assert first is mark and isinstance(group, GroupItem)


def test_daub_document_is_fixed_at_run_start():
    opener = FakeOpener()
    built, active, outcome = _build_and_open(
        opener, "daub.open_document(BUILT)\nassert daub.document is not BUILT\n"
    )
    assert outcome.ok, outcome.detail


def test_without_an_opener_opening_is_refused():
    document = indexed()
    outcome = _run('daub.open_path("x.png")\n', _ctx(document))
    assert outcome.error == "ScriptError: this run cannot open documents"


def test_a_document_not_in_the_run_is_refused():
    document = indexed()
    stranger = indexed()
    ctx = _ctx(document)
    ctx._test_stranger = stranger
    outcome = _run('daub.run_operation("invert", document=daub._test_stranger)\n', ctx)
    assert "is not open" in outcome.error
    assert _state(stranger) == _state(indexed())


# run_operation.


def test_a_refusal_raises_and_rolls_back():
    document = indexed()
    before = _state(document)

    outcome = _run(
        """
        daub.run_operation("invert")
        daub.run_operation("blur", radius=2)
        """,
        _ctx(document),
    )

    assert outcome.error.startswith("ScriptError: Blur")
    assert "indexed" in outcome.error
    assert _state(document) == before


def test_an_operation_that_would_select_nothing_refuses_as_a_script_error():
    """One flat opaque colour is all background, so Select subject has nothing
    to select: a refusal a script catches as any other, not a bare exception."""
    document = rgba_doc()
    document.layers[0].pixels[:] = (90, 90, 90, 255)
    before = _state(document)

    outcome = _run(
        """
        daub.run_operation("invert")
        daub.run_operation("remove_background", output="select_subject")
        """,
        _ctx(document),
    )

    assert outcome.error.startswith("ScriptError: Remove Background")
    assert "nothing selected" in outcome.error
    assert _state(document) == before


# Control: reverted by dropping unknown keys silently, as a macro does; this
# goes red.
def test_an_unknown_keyword_raises_and_rolls_back():
    document = indexed()
    before = _state(document)

    outcome = _run(
        """
        daub.run_operation("invert")
        daub.run_operation("brightness_contrast", brightnes=40)
        """,
        _ctx(document),
    )

    assert outcome.error.startswith("ScriptError: ")
    assert "'brightnes'" in outcome.error
    assert "brightness" in outcome.error
    assert _state(document) == before


@pytest.mark.parametrize(
    "call, fragment",
    [
        ('daub.run_operation("no_such_thing")', "no operation called 'no_such_thing'"),
        ('daub.run_operation("brightness_contrast", brightness="lots")', "must be a number"),
        ('daub.run_operation("brightness_contrast", brightness=object())', "cannot hold"),
    ],
)
def test_bad_operation_calls_raise_script_error(call, fragment):
    document = indexed()
    outcome = _run(call + "\n", _ctx(document))
    assert outcome.error.startswith("ScriptError"), outcome.error
    assert fragment in outcome.error


def test_an_out_of_range_value_clamps():
    by_script, by_hand = indexed(), indexed()
    option = next(
        o for o in OPERATIONS["brightness_contrast"]().options_schema() if o.name == "brightness"
    )
    values = {o.name: o.default for o in OPERATIONS["brightness_contrast"]().options_schema()}
    values["brightness"] = option.clamp(10_000)
    OPERATIONS["brightness_contrast"]().apply(by_hand, values)

    outcome = _run(
        'daub.run_operation("brightness_contrast", brightness=10_000)\n', _ctx(by_script)
    )

    assert outcome.ok, outcome.detail
    assert _state(by_script) == _state(by_hand)


def test_run_operation_reports_whether_anything_changed():
    document = indexed()
    outcome = _run(
        """
        print(daub.run_operation("brightness_contrast"))
        print(daub.run_operation("invert"))
        """,
        _ctx(document),
    )
    assert outcome.output.split() == ["False", "True"]


# The unrecorded-edit warning.


# Control: reverted by making `content_check` return a constant; this goes red.
def test_a_direct_write_is_reported_as_unrecorded():
    edited, clean = indexed(), indexed()

    outcome = _run("daub.document.layers[0].pixels[0, 0] = 5\n", _ctx(edited, clean))

    assert outcome.ok
    assert outcome.bypassed == (edited,)
    assert outcome.changed == ()


# Running.


def test_the_main_guard_runs_nothing_and_output_is_captured(capsys):
    document = indexed()
    outcome = _run(
        """
        print("top level")
        import sys
        print("to stderr", file=sys.stderr)
        if __name__ == "__main__":
            print("main")
        """,
        _ctx(document),
    )
    assert outcome.output == "top level\nto stderr\n"
    assert capsys.readouterr().out == ""


def test_a_run_with_no_document_can_still_run_but_cannot_edit():
    outcome = run_script(
        ScriptEntry("t", "T", Path("t.py")), b'daub.run_operation("invert")\n', ScriptContext([])
    )
    assert outcome.error == "ScriptError: no document is open"


def test_summarise_names_what_needs_acting_on():
    document = indexed()
    outcome = _run("daub.document.layers[0].pixels[0, 0] = 5\n", _ctx(document))
    short, lines = scripting.summarise(outcome, lambda doc: "a.png")
    assert short == 'Script "T" ran; a.png changed outside undo'
    assert lines == [
        "Changed without going through daub, and that change cannot be undone: a.png"
    ]


# Control: reverted by saying "nothing changed" whatever `incomplete` and
# `bypassed` hold; the two caveated cases go red.
def test_summarise_says_nothing_changed_only_when_that_is_true():
    document = indexed()
    name_of = lambda doc: "a.png"  # noqa: E731
    failed = scripting.ScriptOutcome(title="T", error="RuntimeError: boom")
    stuck = scripting.ScriptOutcome(
        title="T", error="RuntimeError: boom", rolled_back=(document,), incomplete=(document,)
    )
    cancelled = scripting.ScriptOutcome(title="T", cancelled=True, bypassed=(document,))

    assert scripting.summarise(failed, name_of)[0] == (
        'Script "T" failed, nothing changed: RuntimeError: boom'
    )
    assert scripting.summarise(stuck, name_of)[0] == (
        'Script "T" failed: RuntimeError: boom; a.png could not be fully rolled back'
    )
    assert scripting.summarise(cancelled, name_of)[0] == (
        'Script "T" was cancelled; a.png changed outside undo'
    )


# Discovery.


def test_discovery_lists_plain_scripts_only(tmp_path):
    for name in ("b.py", "a.py", "_private.py", ".hidden.py", "notes.txt"):
        (tmp_path / name).write_text("")
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (tmp_path / "folder.py").mkdir()

    entries = discover_scripts(tmp_path)

    assert [(e.name, e.title, e.path) for e in entries] == [
        ("a", "a", tmp_path / "a.py"),
        ("b", "b", tmp_path / "b.py"),
    ]


def test_an_absent_root_is_no_scripts_and_is_not_created(tmp_path):
    root = tmp_path / "nowhere"
    assert discover_scripts(root) == []
    assert not root.exists()


def test_the_root_defaults_under_user_data_and_the_override_replaces_it(tmp_path):
    env = {"XDG_DATA_HOME": str(tmp_path), "LOCALAPPDATA": str(tmp_path)}
    assert script_root(env) == user_data_dir(env) / "scripts"
    assert script_root({**env, scripting.ENV_SCRIPT_PATH: str(tmp_path / "x")}) == tmp_path / "x"


def test_script_error_is_reachable_from_daub():
    assert ScriptContext.ScriptError is ScriptError


FIRE = ((0, (0, 0, 0)), (255, (255, 128, 0)))


def test_a_preset_runs_through_run_operation_as_its_values_would(preset_dir):
    preset_store.save("Fire", "gradient_map", {"gradient": FIRE, "offset": 9}, preset_dir)
    ran, direct = rgba_doc(), rgba_doc()
    ctx = _ctx(ran)
    assert ctx.preset("gradient_map", "fIRE") == {"gradient": FIRE, "offset": 9}
    outcome = _run(
        'daub.run_operation("gradient_map", **daub.preset("gradient_map", "Fire"))\n', ctx
    )
    assert outcome.ok
    OPERATIONS["gradient_map"]().apply(direct, {"gradient": FIRE, "offset": 9})
    assert np.array_equal(ran.active_layer.pixels, direct.active_layer.pixels)


def test_a_drop_shadow_preset_with_a_colour_runs_as_its_values_would(preset_dir):
    held = {"distance": 2, "opacity": 80, "shadow_colour": (200, 10, 10, 255)}
    preset_store.save("Red", "drop_shadow", held, preset_dir)
    ran, direct = rgba_doc(), rgba_doc()
    ctx = _ctx(ran)
    assert ctx.preset("drop_shadow", "Red") == held
    outcome = _run(
        'daub.run_operation("drop_shadow", **daub.preset("drop_shadow", "Red"))\n', ctx
    )
    assert outcome.ok
    operation = OPERATIONS["drop_shadow"]()
    defaults = {option.name: option.default for option in operation.options_schema()}
    operation.apply(direct, {**defaults, **held})
    assert np.array_equal(ran.active_layer.pixels, direct.active_layer.pixels)
    assert not np.array_equal(ran.active_layer.pixels, rgba_doc().active_layer.pixels)


def test_gradient_map_per_frame_reads_gradient_maps_presets(preset_dir):
    preset_store.save("Fire", "gradient_map", {"gradient": FIRE, "offset": 9}, preset_dir)
    ctx = _ctx(rgba_doc())
    assert ctx.preset("frame_gradient_map", "Fire") == {"gradient": FIRE, "offset": 9}


def test_a_preset_found_after_it_was_saved_mid_session(preset_dir):
    ctx = _ctx(rgba_doc())
    with pytest.raises(ScriptError, match="no preset called 'Fire'"):
        ctx.preset("gradient_map", "Fire")
    preset_store.save("Fire", "gradient_map", {"offset": 1}, preset_dir)
    assert ctx.preset("gradient_map", "Fire") == {"offset": 1}


def test_a_material_only_preset_comes_with_the_materials_stops(preset_dir):
    preset_store.save("Gold", "metallize", {"material": "gold"}, preset_dir)
    values = _ctx(rgba_doc()).preset("metallize", "Gold")
    assert values == {"material": "gold", "gradient": MATERIALS["gold"]}


def test_a_preset_keeps_its_own_values_over_a_coupled_option(preset_dir):
    held = {"material": "gold", "gradient": FIRE}
    preset_store.save("Mine", "metallize", held, preset_dir)
    assert _ctx(rgba_doc()).preset("metallize", "Mine") == held


def test_preset_refuses_an_unknown_operation_a_missing_name_and_a_broken_file(preset_dir):
    ctx = _ctx(rgba_doc())
    with pytest.raises(ScriptError, match="no operation called 'nope'"):
        ctx.preset("nope", "Fire")
    with pytest.raises(ScriptError, match="no preset called 'Nothing'"):
        ctx.preset("gradient_map", "Nothing")
    folder = preset_dir / "gradient_map"
    folder.mkdir(parents=True)
    (folder / "blue-fire.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(ScriptError, match="'Blue Fire' did not load: not readable as JSON"):
        ctx.preset("gradient_map", "Blue Fire")
    with pytest.raises(ScriptError, match="is text"):
        ctx.preset("gradient_map", None)


def test_a_failed_preset_goes_by_the_name_it_gave_itself(preset_dir):
    folder = preset_dir / "gradient_map"
    folder.mkdir(parents=True)
    bad = {
        "format": preset_store.FORMAT,
        "version": preset_store.VERSION,
        "operation": "gradient_map",
        "name": "Sea Foam",
        "values": {"gradient": "not stops"},
    }
    (folder / "macro.json").write_text(json.dumps(bad), encoding="utf-8")
    ctx = _ctx(rgba_doc())
    with pytest.raises(ScriptError, match="'sea foam' did not load"):
        ctx.preset("gradient_map", "sea foam")
    # A stem the slug of an unrelated, unreadable name would hit is not this file.
    with pytest.raises(ScriptError, match="no preset called"):
        ctx.preset("gradient_map", "\u706b\u708e")
