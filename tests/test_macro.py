"""The macro model and its store: the on-disk shape, what loading refuses,
how a new macro's file name is chosen, and that writing is atomic."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.group import GroupItem
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import CancelAfter, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.blur import INDEXED_UNAVAILABLE_REASON as BLUR_INDEXED_REASON
from daubed.ops.macro import (
    FALLBACK_NAME,
    FORMAT,
    Macro,
    MacroError,
    MacroOutcome,
    MacroStep,
    check,
    replay,
    slugify,
    unique_name,
)
from tests.ops_fixtures import indexed_doc, rgba_doc


def _values(name, **changes):
    """An operation's resolved values after `set_option`, the shape a
    recorder captures."""
    operation = OPERATIONS[name]()
    for key, value in changes.items():
        operation.set_option(key, value)
    return operation.options


def _file(root, stem, data):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{stem}.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")
    return path


def _valid(**overrides):
    data = {
        "format": FORMAT,
        "version": 1,
        "title": "Pass",
        "steps": [{"operation": "invert", "values": {}}],
    }
    data.update(overrides)
    return data


# Round trip.


def test_a_macro_survives_a_trip_through_its_file(macro_dir):
    """Positive control: a `ColourOption` RGBA and a `CurveOption`'s nested
    point pairs are tuples when captured and lists once JSON has held them,
    so without canonicalisation on load the two macros compare unequal."""
    curve = _values("curves")["curve"]
    curve["channels"]["red"] = ((0, 0), (128, 200), (255, 255))
    steps = (
        MacroStep("hue_saturation", _values("hue_saturation", hue=37)),
        MacroStep("outline", _values("outline", outline_colour=(10, 20, 30, 255))),
        MacroStep("curves", _values("curves", curve=curve)),
        MacroStep("crystallize", {"cell_size": 11, "irregularity": 80, "seed": 54321}),
        MacroStep("oil_paint", {"radius": 7, "strength": 83}),
        MacroStep("pastel", {"radius": 5, "strength": 64, "grain": 90, "seed": 364}),
    )
    original = Macro(name="recolour", title="Sprite recolour pass", steps=steps)

    path = macro_store.save(original, macro_dir)
    assert path == macro_dir / "recolour.json"
    macros, failures = macro_store.load_all(macro_dir)

    assert failures == []
    assert macros == [original]
    loaded = macros[0]
    assert loaded.steps[1].values == _values("outline", outline_colour=(10, 20, 30, 255))
    assert loaded.steps[1].values["outline_colour"] == (10, 20, 30, 255)
    assert loaded.steps[2].values["curve"]["channels"]["red"] == ((0, 0), (128, 200), (255, 255))


def test_the_file_is_the_documented_shape(macro_dir):
    macro = Macro("m", "Title", (MacroStep("outline", {"outline_colour": (1, 2, 3, 4)}),))
    data = json.loads(macro_store.save(macro, macro_dir).read_text(encoding="utf-8"))
    assert data == {
        "format": "daubED macro",
        "version": 1,
        "title": "Title",
        "steps": [{"operation": "outline", "values": {"outline_colour": [1, 2, 3, 4]}}],
    }


def test_a_step_does_not_share_the_callers_dict():
    values = {"hue": 5}
    step = MacroStep("hue_saturation", values)
    values["hue"] = 99
    assert step.values == {"hue": 5}


def test_a_title_is_kept_verbatim_including_non_ascii(macro_dir):
    macro = Macro("m", "Ombré pass: 2 × outline", (MacroStep("invert"),))
    macro_store.save(macro, macro_dir)
    assert macro_store.load_all(macro_dir)[0] == [macro]


# What loading refuses, and what it does not.


@pytest.mark.parametrize(
    "data",
    [
        [],
        _valid(format="something else"),
        _valid(version=5),
        _valid(version=True),
        _valid(version=False),
        _valid(version="1"),
        _valid(version=1.5),
        _valid(version=5.0),
        _valid(version=float("nan")),
        _valid(version=1.0, steps=[{"command": "edit-deselect"}]),
        _valid(title=""),
        _valid(title=7),
        _valid(steps=[]),
        _valid(steps={"operation": "invert"}),
        _valid(steps=["invert"]),
        _valid(steps=[{"values": {}}]),
        _valid(steps=[{"operation": ""}]),
        _valid(steps=[{"operation": "invert", "values": [1, 2]}]),
        _valid(steps=[{"operation": "invert", "values": None}]),
    ],
)
def test_a_malformed_file_is_refused_at_load(data):
    with pytest.raises(MacroError):
        Macro.from_json_ready(data, "m")


@pytest.mark.parametrize(
    ("written", "steps"),
    [
        (1.0, [{"operation": "invert", "values": {}}]),
        (2.0, [{"command": "edit-deselect"}]),
    ],
)
def test_a_whole_float_version_reads_as_that_version(macro_dir, written, steps):
    """JSON has one number type, so a writer that emits `1.0` wrote version 1:
    the file must load, through the store too, exactly as the int form does."""
    as_int = Macro.from_json_ready(_valid(version=int(written), steps=steps), "m")
    assert Macro.from_json_ready(_valid(version=written, steps=steps), "m") == as_int
    _file(macro_dir, "m", _valid(version=written, steps=steps))
    assert macro_store.load_all(macro_dir) == ([as_int], [])


def test_an_unknown_operation_loads_rather_than_refusing():
    """An addon's operation may simply not be registered yet; refusing that
    belongs to running the macro, where it is known."""
    macro = Macro.from_json_ready(_valid(steps=[{"operation": "no_such_op"}]), "m")
    assert macro.steps == (MacroStep("no_such_op", {}),)


def test_unknown_and_missing_value_keys_load_as_written():
    """Dropping an unknown key and defaulting a missing one needs the running
    operation's schema, so the model keeps exactly what the file says."""
    data = _valid(steps=[{"operation": "hue_saturation", "values": {"hew": 12}}])
    assert Macro.from_json_ready(data, "m").steps[0].values == {"hew": 12}


@pytest.mark.parametrize("name", ["", " ", ".", "..", ".hidden", "a/b", "a\\b"])
def test_a_name_that_is_not_a_plain_file_stem_is_refused(name):
    with pytest.raises(MacroError):
        Macro(name, "Title", (MacroStep("invert"),))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object(), {1: 2}])
def test_a_value_json_cannot_hold_is_refused(value):
    with pytest.raises(MacroError):
        MacroStep("invert", {"x": value})


# The store.


def test_the_tests_macro_directory_is_isolated(macro_dir):
    assert macro_store.macro_root() == macro_dir


def test_the_default_root_is_under_the_user_data_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    assert macro_store.macro_root({"XDG_DATA_HOME": str(tmp_path)}) == (
        tmp_path / "daubED" / "macros"
    )


def test_the_override_replaces_the_default(tmp_path):
    env = {macro_store.ENV_MACRO_PATH: str(tmp_path / "x"), "XDG_DATA_HOME": "/nowhere"}
    assert macro_store.macro_root(env) == tmp_path / "x"


def test_a_missing_directory_is_no_macros_and_is_not_created(macro_dir):
    assert macro_store.load_all(macro_dir) == ([], [])
    assert not macro_dir.exists()


def test_the_first_save_creates_the_directory_and_leaves_no_temp_file(macro_dir):
    macro_store.save(Macro("m", "T", (MacroStep("invert"),)), macro_dir)
    assert sorted(p.name for p in macro_dir.iterdir()) == ["m.json"]


def test_a_broken_file_is_reported_and_the_rest_still_load(macro_dir):
    good = Macro("b-good", "Good", (MacroStep("invert"),))
    macro_store.save(good, macro_dir)
    _file(macro_dir, "a-not-json", "{nope")
    # json.loads raises RecursionError, not ValueError, on this.
    _file(macro_dir, "a-too-deep", "[" * 20_000 + "]" * 20_000)
    # And a plain ValueError, not JSONDecodeError, on this.
    _file(macro_dir, "a-too-long", '{"a": ' + "9" * 5000 + "}")
    _file(macro_dir, "c-wrong-shape", _valid(version=9))
    (macro_dir / "d-not-utf8.json").write_bytes(b"\xff\xfe\x00")
    _file(macro_dir, "ignored", "{}").rename(macro_dir / "ignored.txt")
    _file(macro_dir, ".hidden", "{nope")

    macros, failures = macro_store.load_all(macro_dir)

    assert macros == [good]
    assert [f.name for f in failures] == [
        "a-not-json", "a-too-deep", "a-too-long", "c-wrong-shape", "d-not-utf8"
    ]
    assert all(f.reason for f in failures)
    assert failures[0].path == str(macro_dir / "a-not-json.json")


def test_macros_load_in_file_name_order(macro_dir):
    for stem in ("c", "a", "b"):
        macro_store.save(Macro(stem, stem.upper(), (MacroStep("invert"),)), macro_dir)
    assert [m.name for m in macro_store.load_all(macro_dir)[0]] == ["a", "b", "c"]


def test_saving_under_an_existing_name_replaces_it(macro_dir):
    macro_store.save(Macro("m", "Old", (MacroStep("invert"),)), macro_dir)
    newer = Macro("m", "New", (MacroStep("sepia"),))
    macro_store.save(newer, macro_dir)
    assert macro_store.load_all(macro_dir)[0] == [newer]


def test_a_save_that_fails_at_the_swap_leaves_the_old_file(macro_dir, monkeypatch):
    old = Macro("m", "Old", (MacroStep("invert"),))
    path = macro_store.save(old, macro_dir)
    before = path.read_bytes()

    def dies(*_args):
        raise OSError("simulated crash at the swap")

    monkeypatch.setattr(os, "replace", dies)
    with pytest.raises(OSError):
        macro_store.save(Macro("m", "New", (MacroStep("sepia"),)), macro_dir)
    assert path.read_bytes() == before
    assert sorted(p.name for p in macro_dir.iterdir()) == ["m.json"]


def test_delete_reports_whether_there_was_a_file(macro_dir):
    macro_store.save(Macro("m", "T", (MacroStep("invert"),)), macro_dir)
    assert macro_store.delete("m", macro_dir) is True
    assert macro_store.delete("m", macro_dir) is False
    assert not (macro_dir / "m.json").exists()


def test_delete_refuses_a_name_outside_the_directory(macro_dir, tmp_path):
    victim = tmp_path / "victim.json"
    victim.write_text("{}", encoding="utf-8")
    with pytest.raises(MacroError):
        macro_store.delete("../victim", macro_dir)
    assert victim.exists()


# Choosing a new macro's file name.


@pytest.mark.parametrize(
    "title, slug",
    [
        ("Sprite recolour pass", "sprite-recolour-pass"),
        ("  Outline + Shadow!! (v2) ", "outline-shadow-v2"),
        ("-Already-Dashed-", "already-dashed"),
        ("a - - b", "a-b"),
        ("MiXeD 123", "mixed-123"),
        ("Ombré", "ombr"),
        ("!!!", FALLBACK_NAME),
        ("", FALLBACK_NAME),
        ("éé", FALLBACK_NAME),
    ],
)
def test_slugify(title, slug):
    assert slugify(title) == slug


def test_a_colliding_name_gets_the_next_free_suffix():
    assert unique_name("Pass", []) == "pass"
    assert unique_name("Pass", ["pass"]) == "pass-2"
    assert unique_name("Pass", ["pass", "pass-2", "pass-4"]) == "pass-3"
    assert unique_name("!!", ["macro"]) == "macro-2"


def test_a_collision_ignores_case():
    """Two stems differing only in case are one file on Windows and macOS."""
    assert unique_name("Pass", ["PASS"]) == "pass-2"


def test_a_new_name_avoids_broken_files_too(macro_dir):
    macro_store.save(Macro("pass", "Pass", (MacroStep("invert"),)), macro_dir)
    _file(macro_dir, "pass-2", "{nope")
    assert macro_store.new_name("Pass", macro_dir) == "pass-3"
    assert macro_store.new_name("Pass", Path(macro_dir) / "absent") == "pass"


def test_the_default_title_is_the_first_unused_macro_number():
    assert macro_store.default_title([]) == "Macro 1"
    assert macro_store.default_title(["Outline", "Macro 2"]) == "Macro 1"
    assert macro_store.default_title(["Macro 1", " macro 2 ", "Macro 4"]) == "Macro 3"


def test_finding_a_title_ignores_case_and_spaces_and_can_skip_one_macro():
    a = Macro("a", "Outline", (MacroStep("invert"),))
    b = Macro("b", "Recolour", (MacroStep("invert"),))
    assert macro_store.find_by_title("  OUTLINE ", [a, b]) is a
    assert macro_store.find_by_title("Outlines", [a, b]) is None
    assert macro_store.find_by_title("outline", [a, b], exclude="a") is None
    assert macro_store.find_by_title("recolour", [a, b], exclude="a") is b


@pytest.mark.parametrize("name", sorted(OPERATIONS))
def test_every_registered_operations_values_survive_the_file(name):
    """Every value shape a registered operation hands a recorder, defaults
    included, must be one a macro file can hold and give back unchanged."""
    macro = Macro("m", "T", (MacroStep(name, OPERATIONS[name]().options),))
    data = json.loads(json.dumps(macro.to_json_ready(), allow_nan=False))
    assert Macro.from_json_ready(data, "m") == macro


# Replay.


def _state(document):
    """Every layer's pixels and the palette, for a byte-identity comparison."""
    palette = document.palette
    return (
        tuple(layer.pixels.tobytes() for layer in document.layers),
        None if palette is None else (palette.entries.tobytes(), palette.trns_length),
    )


def _macro(*steps):
    return Macro("m", "M", tuple(MacroStep(name, values) for name, values in steps))


def _hand(document, *steps):
    for name, values in steps:
        OPERATIONS[name]().apply(document, values)


def _damaged_rgba():
    """A 24x24 periodic truecolour image with a small hole of a colour found
    nowhere else, selected, so Smart Fill has something to restore."""
    yy, xx = np.mgrid[0:24, 0:24]
    phase = (yy % 3) * 4 + (xx % 4)
    pixels = np.empty((24, 24, 4), dtype=np.uint8)
    pixels[:, :, 0] = phase * 20
    pixels[:, :, 1] = 255 - phase * 15
    pixels[:, :, 2] = (phase * 97) % 256
    pixels[:, :, 3] = 255
    pixels[8:14, 8:14] = (1, 2, 3, 255)
    document = Document(
        size=Size(24, 24), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )
    document.selection = Selection.from_rect(Rect(8, 8, 6, 6))
    return document


# Control: reverted by running the prepared steps in reverse; this goes red.
def test_replay_keeps_the_recorded_order():
    """Two operations that do not commute, since an Invert-only chain would
    stay green under a reversed run."""
    brighten = ("brightness_contrast", _values("brightness_contrast", brightness=40))
    invert = ("invert", {})
    forward, backward = rgba_doc(), rgba_doc()
    _hand(forward, brighten, invert)
    _hand(backward, invert, brighten)
    assert _state(forward) != _state(backward)

    replayed = rgba_doc()
    outcome = replay(_macro(brighten, invert), replayed)

    assert outcome == MacroOutcome(applied=2, no_ops=0)
    assert _state(replayed) == _state(forward)
    (item,) = replayed.history.undo_items()
    assert isinstance(item, GroupItem)
    assert item.description == 'Macro "M"'


# Control: reverted by deleting the `_fold` call after the loop; this goes red.
def test_a_replay_is_one_undo_entry_that_undoes_and_redoes_the_whole_run():
    document = rgba_doc()
    _hand(document, ("invert", {}))
    before = _state(document)
    steps = (
        ("invert", {}),
        ("brightness_contrast", _values("brightness_contrast", brightness=40)),
        ("hue_saturation", _values("hue_saturation", hue=37)),
    )

    replay(_macro(*steps), document)
    after = _state(document)

    assert len(document.history.undo_items()) == 2
    document.history.undo(document)
    assert _state(document) == before
    document.history.redo(document)
    assert _state(document) == after


# Control: reverted by resolving the fold's mark as the undo list's length
# before the run rather than its top item; this goes red.
def test_a_replay_on_a_full_stack_still_folds_every_step():
    """Each step's push evicts the oldest item, so the length never rises and
    a count taken before the run folds only the last step."""
    document = rgba_doc()
    document.history = HistoryStack(max_items=3)
    _hand(document, ("invert", {}), ("invert", {}))
    top = document.history.undo_items()[-1]
    before = _state(document)

    replay(_macro(("invert", {}), ("hue_saturation", {"hue": 37})), document)

    items = document.history.undo_items()
    assert items[0] is top
    assert len(items) == 2
    document.history.undo(document)
    assert _state(document) == before


def test_a_macro_that_changes_nothing_leaves_the_history_alone():
    document = rgba_doc()
    _hand(document, ("invert", {}))
    items = document.history.undo_items()

    outcome = replay(_macro(("brightness_contrast", _values("brightness_contrast")),), document)

    assert outcome == MacroOutcome(applied=0, no_ops=1)
    assert document.history.undo_items() == items


# Control: reverted by resolving every step at its schema defaults; this goes red.
def test_replay_carries_the_recorded_values():
    step = ("hue_saturation", _values("hue_saturation", hue=37))
    expected = rgba_doc()
    _hand(expected, step)

    replayed = rgba_doc()
    assert replay(_macro(step), replayed).applied == 1
    assert _state(replayed) == _state(expected)


def test_an_outline_step_recorded_before_its_newer_options_replays_as_it_did():
    """Only `outline_colour`, as a macro saved before Outline grew its
    position, corner, shape and colour-mode options holds. The expected
    result is written out by hand, not computed by today's code: a
    one-pixel square ring around the opaque block, nothing else touched."""
    pixels = np.zeros((7, 7, 4), dtype=np.uint8)
    pixels[2:5, 2:5] = (90, 80, 70, 255)
    document = Document(
        size=Size(7, 7), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )
    expected = pixels.copy()
    expected[1:6, 1:6] = (10, 20, 30, 255)
    expected[2:5, 2:5] = (90, 80, 70, 255)

    outcome = replay(_macro(("outline", {"outline_colour": (10, 20, 30, 255)})), document)

    assert outcome.applied == 1
    np.testing.assert_array_equal(document.layers[0].pixels, expected)


# Control: reverted by skipping the per-step availability check; this goes red.
def test_a_refused_step_leaves_nothing_behind():
    document = indexed_doc()
    before = _state(document)

    outcome = replay(_macro(("blur", {"radius": 3})), document)

    assert outcome.refused_at == 0
    assert not outcome.cancelled
    assert outcome.reason == f"Step 1 (Blur): {BLUR_INDEXED_REASON}"
    assert _state(document) == before
    assert document.history.undo_items() == ()


def test_a_locked_layer_refuses_at_the_first_step_that_would_write_it():
    """Revert `replay` to ask `availability` and Invert writes the lock."""
    document = rgba_doc()
    document.active_layer.locked = True
    before = _state(document)

    outcome = replay(_macro(("invert", {}), ("blur", {"radius": 3})), document)

    assert outcome.refused_at == 0
    assert outcome.reason == "Step 1 (Invert Colours): L0 is locked."
    assert _state(document) == before
    assert document.history.undo_items() == ()


def test_check_greys_a_macro_over_a_locked_layer():
    document = rgba_doc()
    document.active_layer.locked = True
    assert check(_macro(("invert", {})), document) == "Step 1 (Invert Colours): L0 is locked."


def test_an_indexed_palette_adjustment_macro_runs_on_a_locked_layer():
    document = indexed_doc()
    document.active_layer.locked = True
    palette_before = document.palette

    assert check(_macro(("invert", {})), document) == ""
    outcome = replay(_macro(("invert", {})), document)

    assert outcome.applied == 1
    assert document.palette != palette_before


# Control: reverted by removing the rollback loop; this goes red and the
# single-step refusal above stays green.
def test_a_refusal_mid_run_rolls_back_the_earlier_steps():
    document = indexed_doc()
    _hand(document, ("invert", {}))
    before = _state(document)
    top = document.history.undo_items()[-1]

    outcome = replay(_macro(("invert", {}), ("blur", {"radius": 3})), document)

    assert (outcome.applied, outcome.refused_at) == (0, 1)
    assert _state(document) == before
    assert len(document.history.undo_items()) == 1
    assert document.history.undo_items()[-1] is top


# Control: reverted by removing the `discard_redo` call after the rollback;
# this goes red.
def test_a_rolled_back_macro_leaves_nothing_to_redo():
    """The rollback undoes step 1, which would otherwise sit on the redo list
    where one redo re-applies half of a macro that was refused."""
    document = indexed_doc()
    _hand(document, ("invert", {}))
    before = _state(document)

    outcome = replay(_macro(("invert", {}), ("blur", {"radius": 3})), document)

    assert outcome.refused_at == 1
    assert document.history.redo_items() == ()
    assert document.history.redo(document) is None
    assert _state(document) == before


# Control: reverted by marking with `len(undo_items())` instead of the top
# item; this goes red and the rollback test above stays green.
def test_a_rollback_survives_a_full_history_stack():
    document = indexed_doc()
    document.history = HistoryStack(max_items=2)
    _hand(document, ("invert", {}), ("invert", {}))
    assert len(document.history.undo_items()) == 2
    before = _state(document)
    top = document.history.undo_items()[-1]

    outcome = replay(_macro(("invert", {}), ("blur", {"radius": 3})), document)

    assert outcome.refused_at == 1
    assert _state(document) == before
    assert document.history.undo_items()[-1] is top


def test_an_unknown_operation_refuses_and_changes_nothing():
    document = rgba_doc()
    before = _state(document)

    outcome = replay(_macro(("invert", {}), ("no_such_op", {})), document)

    assert outcome.refused_at == 1
    assert "does not have" in outcome.reason
    assert _state(document) == before
    assert document.history.undo_items() == ()


def test_an_operation_that_raises_rolls_back_and_refuses():
    """The exception arm rather than the availability one: a Pixelate whose
    `apply` raises, after Invert has already written."""
    from daubed.ops.pixelate import PixelateOperation

    class Raising(PixelateOperation):
        def apply(self, document, values):
            raise RuntimeError("broke mid-run")

    document = rgba_doc()
    before = _state(document)

    outcome = replay(
        _macro(("invert", {}), ("pixelate", {})),
        document,
        operations={**OPERATIONS, "pixelate": Raising},
    )

    assert outcome.refused_at == 1
    assert outcome.reason.startswith("Step 2 (Pixelate) failed:")
    assert _state(document) == before
    assert document.history.undo_items() == ()


# Control: dropping `_resolve`'s choice check let the step clamp to Nearest
# and run; red.
def test_a_choice_this_program_no_longer_offers_refuses_by_name():
    """A macro saved when Pixelate listed Bilinear must not quietly run as
    Nearest now that it does not: the step refuses, naming the value."""
    document = rgba_doc()
    before = _state(document)

    outcome = replay(_macro(("invert", {}), ("pixelate", {"downsample": "bilinear"})), document)

    assert outcome.refused_at == 1
    assert "'bilinear'" in outcome.reason
    assert "'average'" in outcome.reason
    assert _state(document) == before


# Control: routing the colour through `clamp` alone let the step run in the
# default shadow colour; red.
@pytest.mark.parametrize(
    "colour",
    ["red", [0, 0, 255], [0, 0, 255, True], [0, 0, 127.5, 255]],
    ids=["text", "three", "bool", "fraction"],
)
def test_a_colour_that_is_not_four_whole_numbers_refuses(colour):
    """`clamp` reads all of these as the default colour, so a step holding
    one would quietly draw a shadow the file never asked for."""
    document = rgba_doc()
    before = _state(document)
    outcome = replay(
        _macro(("invert", {}), ("drop_shadow", {"shadow_colour": colour})), document
    )
    assert outcome.refused_at == 1
    assert "'Shadow colour'" in outcome.reason
    assert "four whole numbers" in outcome.reason
    assert _state(document) == before


def test_an_out_of_range_colour_component_clamps_rather_than_refusing():
    expected, document = rgba_doc(), rgba_doc()
    replay(_macro(("drop_shadow", {"shadow_colour": [255, 0, 0, 255]})), expected)
    outcome = replay(_macro(("drop_shadow", {"shadow_colour": [999, -5, 0, 300]})), document)
    assert outcome.completed
    assert _state(document) == _state(expected)


def test_a_macro_holding_a_gradient_reads_back_equal(macro_dir):
    stops = ((0, (10, 0, 30)), (100, (200, 0, 0)), (100, (250, 250, 0)), (255, (255, 255, 255)))
    macro = Macro("g", "G", (MacroStep("gradient_map", _values("gradient_map", gradient=stops)),))
    macro_store.save(macro, macro_dir)
    macros, failures = macro_store.load_all(macro_dir)
    assert failures == []
    assert macros == [macro]
    loaded = macros[0]
    expected, document = rgba_doc(), rgba_doc()
    OPERATIONS["gradient_map"]().apply(expected, {"gradient": stops})
    replay(loaded, document)
    assert _state(document) == _state(expected)


# Control: dropping `_resolve`'s gradient check let the step clamp to black
# to white and run; red.
@pytest.mark.parametrize(
    "gradient",
    [[[0, [0, 0, 0]]], [[0, [0, 0, 0]], [300, [1, 1, 1]]], "chrome"],
    ids=["one-stop", "out-of-range", "text"],
)
def test_a_malformed_gradient_refuses_before_any_step_runs(gradient):
    document = rgba_doc()
    before = _state(document)
    outcome = replay(
        _macro(("invert", {}), ("gradient_map", {"gradient": gradient})), document
    )
    assert outcome.refused_at == 1
    assert "'Gradient'" in outcome.reason
    assert _state(document) == before


# Control: reverted by refusing a key the schema does not declare; this goes
# red.
def test_an_unknown_key_is_dropped_and_a_missing_one_defaults():
    written = ("hue_saturation", {"hue": 37, "saturation": 0, "lightness": 0})
    hand_edited = ("hue_saturation", {"hue": 37, "not_a_key": 5})
    expected = rgba_doc()
    replay(_macro(written), expected)

    document = rgba_doc()
    outcome = replay(_macro(hand_edited), document)

    assert outcome == MacroOutcome(applied=1, no_ops=0)
    assert _state(document) == _state(expected)


def test_a_levels_step_from_before_brightness_only_runs_per_channel():
    """A step saved before the option existed lacks its key and takes the
    default, so it keeps the per-channel meaning it was recorded with."""
    expected, document = rgba_doc(), rgba_doc()
    replay(_macro(("levels", {"rgb_gamma": 0.5, "brightness_only": False})), expected)
    replay(_macro(("levels", {"rgb_gamma": 0.5})), document)
    assert _state(document) == _state(expected)
    ticked = rgba_doc()
    replay(_macro(("levels", {"rgb_gamma": 0.5, "brightness_only": True})), ticked)
    assert _state(ticked) != _state(expected)


def test_an_out_of_range_number_clamps_rather_than_refusing():
    expected, document = rgba_doc(), rgba_doc()
    replay(_macro(("hue_saturation", {"hue": 180})), expected)
    outcome = replay(_macro(("hue_saturation", {"hue": 100000})), document)
    assert outcome.completed
    assert _state(document) == _state(expected)


# Control: reverted by resolving each step's values lazily inside the run
# loop, the rollback path; this goes red on the redo list.
@pytest.mark.parametrize(
    "bad_step",
    [
        ("hue_saturation", {"hue": "a lot"}),
        ("set_alpha_max", {"include_transparent": "false"}),
        ("levels", {"rgb_gamma": "steep"}),
    ],
)
def test_a_value_its_option_cannot_take_refuses_before_any_step_runs(bad_step):
    """Refused up front rather than rolled back. A rollback also leaves the
    document and both history lists as they were, so what tells the two
    apart is whether step 1's `apply` was ever called."""
    calls = []

    class CountingInvert(OPERATIONS["invert"]):
        def apply(self, document, values):
            calls.append(values)
            return super().apply(document, values)

    operations = {**OPERATIONS, "invert": CountingInvert}
    document = rgba_doc()
    before = _state(document)

    outcome = replay(_macro(("invert", {}), bad_step), document, operations)

    assert calls == []
    assert outcome.refused_at == 1
    assert not outcome.cancelled
    assert outcome.reason.startswith("Step 2 (")
    assert _state(document) == before
    assert document.history.undo_items() == ()
    assert document.history.redo_items() == ()


def test_check_names_a_bad_value_and_an_unavailable_step():
    document = indexed_doc()
    assert check(_macro(("invert", {})), document) == ""
    assert check(_macro(("invert", {}), ("blur", {})), document).startswith("Step 2 (Blur):")
    reason = check(_macro(("set_alpha_max", {"include_transparent": 1})), document)
    assert reason.startswith("Step 1 (")


def test_a_step_that_changes_nothing_is_counted_and_the_run_goes_on():
    document = rgba_doc()
    identity = ("brightness_contrast", _values("brightness_contrast"))
    outcome = replay(_macro(identity, ("invert", {})), document)
    assert outcome == MacroOutcome(applied=1, no_ops=1)
    assert len(document.history.undo_items()) == 1


def test_a_long_running_step_reports_through_the_progress_given():
    document = _damaged_rgba()
    progress = RecordingProgress()

    outcome = replay(_macro(("smart_fill", {"patch_size": 3})), document, progress=progress)

    assert outcome == MacroOutcome(applied=1, no_ops=0)
    assert progress.calls
    assert len(document.history.undo_items()) == 1


# Control: reverted by deleting the `except Cancelled` arm, so the cancel
# falls into the generic arm and rolls back; this goes red.
def test_a_cancel_stops_the_macro_and_keeps_the_steps_before_it():
    expected = _damaged_rgba()
    _hand(expected, ("invert", {}))
    document = _damaged_rgba()

    outcome = replay(
        _macro(("invert", {}), ("smart_fill", {"patch_size": 3}), ("invert", {})),
        document,
        progress=CancelAfter(1),
    )

    assert outcome.cancelled
    assert (outcome.applied, outcome.refused_at) == (1, 1)
    assert "cancelled" in outcome.reason
    assert _state(document) == _state(expected)
    assert len(document.history.undo_items()) == 1
    assert document.history.redo_items() == ()


# Control: reverted by deleting the `_fold` call in the `Cancelled` arm; this
# goes red. Two kept steps, since one kept step is one item either way.
def test_the_steps_a_cancel_keeps_undo_together():
    document = _damaged_rgba()
    before = _state(document)
    brighten = ("brightness_contrast", _values("brightness_contrast", brightness=40))

    outcome = replay(
        _macro(("invert", {}), brighten, ("smart_fill", {"patch_size": 3})),
        document,
        progress=CancelAfter(1),
    )

    assert outcome.cancelled
    assert (outcome.applied, outcome.refused_at) == (2, 2)
    assert len(document.history.undo_items()) == 1
    document.history.undo(document)
    assert _state(document) == before


def test_a_replay_leaves_the_registered_class_defaults_alone():
    replay(_macro(("hue_saturation", {"hue": 37})), rgba_doc())
    assert OPERATIONS["hue_saturation"]().options["hue"] == 0


# Scatter Colours' pool.


def test_a_step_with_a_malformed_pool_refuses():
    from daubed.ops.macro import resolve_value

    option = OPERATIONS["scatter"]().find_option("pool")
    value, reason = resolve_value(option, {"indices": [[300, 1]], "colours": []}, "Step 1")
    assert value is None
    assert reason.startswith("Step 1: 'Colours' is not a usable pool, ")


def test_a_pool_is_summarised_as_counts():
    from daubed.ops.macro import describe_steps

    pool = {"indices": [[1, 1], [2, 1], [3, 1]], "colours": [[[0, 0, 0], 1]]}
    (line,) = describe_steps(Macro("speckle", "Speckle", (MacroStep("scatter", {"pool": pool}),)))
    assert "3 indices, 1 colour" in line


def test_text_and_index_table_values_resolve_and_print_on_one_line():
    from daubed.core.options import RemapOption, TextOption
    from daubed.ops.macro import _format_value, resolve_value

    text, remap = TextOption("translation", "Translation"), RemapOption("remap", "Row")
    assert resolve_value(text, "1:2=3:4", "step 1") == ("1:2=3:4", "")
    value, reason = resolve_value(text, 7, "step 1")
    assert value is None and "not usable text" in reason
    assert resolve_value(remap, list(range(256)), "step 1") == (tuple(range(256)), "")
    value, reason = resolve_value(remap, np.arange(256), "step 1")
    assert value is None and "index table" in reason

    assert _format_value(tuple(range(256)), remap) == "row of 256"
    assert _format_value('"128:143=[255,0,0]:[64,0,0]", "1:2=3:4"', text) == (
        '"128:143=[255,0,0]:[64,0,0]", ...'
    )
    assert _format_value("1:2=3:4\n 5:6=7:8", text) == "1:2=3:4 5:6=7:8"

