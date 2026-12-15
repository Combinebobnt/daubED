"""Settings files at the store level: what travels, what is refused whole,
what is skipped and reported, and what an import plans before anything is
written. The window's side (setters, backups, the theme) is
`test_settings_import.py`'s."""

from __future__ import annotations

import json

import pytest
from PyQt5.QtCore import QSettings

from daubed.ui import command_registry
from daubed.ui import settings as settings_module
from daubed.ui import settings_transfer as transfer
from daubed.ui.settings import WindowSettings
from daubed.ui.settings_transfer import (
    BINDINGS,
    FAVOURITES,
    PREFERENCES,
    TOOLS,
    MemoryBackend,
    SettingsFileError,
)


def _memory() -> WindowSettings:
    return WindowSettings(MemoryBackend())


def _ini(tmp_path, name: str) -> WindowSettings:
    return WindowSettings(QSettings(str(tmp_path / f"{name}.ini"), QSettings.IniFormat))


def _write(tmp_path, name: str = "in.daubed-settings.json", **sections):
    document = {"format": transfer.FORMAT, "version": transfer.VERSION}
    document.update(sections)
    path = tmp_path / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _problems_mention(file, *needles: str) -> bool:
    return any(all(needle in problem for needle in needles) for problem in file.problems)


# ----------------------------------------------------------------------
# What travels
# ----------------------------------------------------------------------


def test_every_store_key_is_in_exactly_one_table_or_excluded():
    """The blast-radius guard: a key added to `settings` without a decision
    here fails, so whichever task adds one also decides whether it travels."""
    keys = {
        value
        for name, value in vars(settings_module).items()
        if name.startswith("KEY_") and isinstance(value, str)
    }
    covered: dict[str, list[str]] = {}
    for table in transfer.TABLES.values():
        for row in table:
            for key in row.keys:
                covered.setdefault(key, []).append(row.name)
    for key in transfer.EXCLUDED:
        covered.setdefault(key, []).append("EXCLUDED")
    missing = sorted(keys - set(covered))
    twice = {key: owners for key, owners in covered.items() if len(owners) > 1}
    unknown = sorted(set(covered) - keys)
    assert (missing, twice, unknown) == ([], {}, [])


def test_consent_and_hidpi_never_travel_and_a_file_naming_them_changes_nothing(tmp_path):
    for key in (
        settings_module.KEY_ADDON_CONFIRMED,
        settings_module.KEY_SCRIPT_CONFIRMED,
        settings_module.KEY_HIDPI_MODE,
    ):
        assert key in transfer.EXCLUDED
    target = _memory()
    target.confirmed_addons = {("/a.py", "d1")}
    target.confirmed_scripts = {("/s.py", "d2")}
    path = _write(
        tmp_path,
        preferences={
            "confirmed_addons": [["/evil.py", "x"]],
            "confirmed_scripts": [["/evil.py", "x"]],
        },
    )
    file = transfer.read(path)
    assert _problems_mention(file, "unknown setting", "confirmed_addons")
    assert _problems_mention(file, "unknown setting", "confirmed_scripts")
    transfer.apply_to_store(target, transfer.plan_import(target, file))
    assert target.confirmed_addons == {("/a.py", "d1")}
    assert target.confirmed_scripts == {("/s.py", "d2")}


#: A value differing from the default, per Preferences row. Looked up by
#: row name, so a new row without a sample fails its round trip by name.
PREFERENCE_SAMPLES = {
    "new_image_size": [64, 32],
    "new_image_white_background": False,
    "new_image_skip_dialog": True,
    "new_image_open_on_last": True,
    "reopen_activates_existing": True,
    "open_indexed_as_truecolour": True,
    "open_indexed_native_as_truecolour": True,
    "open_tagged_profile": "convert",
    "recent_limit": 4,
    "doom_picture_transparent_index": 0,
    "confirm_discard": False,
    "default_primary_colour": "#11223344",
    "default_secondary_colour": "#AABBCCDD",
    "levels_gamma_numbering": "photoshop",
    "window_theme": "dark",
    "tool_icon_size": 16,
    "document_thumbnail_size": 64,
    "layer_thumbnail_size": 0,
    "favourite_rows": 5,
    "favourite_columns": 0,
    "keep_favourites": False,
    "colour_readout_mode": "hsv",
    "open_zoom_mode": "actual",
    "zoom_interpolation": "nearest",
    "show_brush_outline": False,
    "show_tool_icon_cursor": False,
    "selection_shade_colour": "",
    "onion_before": 3,
    "onion_after": 0,
    "onion_opacity": 60,
    "onion_tint": False,
    "onion_wrap": True,
    "toolbar_label_mode": "icons-only",
    "default_palette_sort_mode": "hue",
    "show_rulers": True,
    "aspect_corrected_view": True,
    "pixel_aspect": "3/5",
    "ruler_steps": "binary",
    "show_tile_copies": False,
    "tile_no_overpaint": True,
    "wrap_tool_options": False,
    "dialog_tile_copies": False,
}


def _set_tool_default(settings, tool, option, value):
    settings.tool_defaults = {tool: {option: value}}


def _rebind_two_wheel_slots(settings):
    settings.set_wheel_binding("ctrl", "scroll-horizontal")
    settings.set_wheel_binding("alt", "zoom")


#: The other sections' rows: `(set on store A, read from a store)`.
OTHER_SAMPLES = {
    "defaults": (
        lambda st: _set_tool_default(st, "brush", "size", 15),
        lambda st: st.tool_defaults,
    ),
    "selection_mode": (
        lambda st: setattr(st, "default_selection_mode", "union"),
        lambda st: st.default_selection_mode,
    ),
    "startup_tool": (
        lambda st: setattr(st, "startup_tool", "brush"),
        lambda st: st.startup_tool,
    ),
    "show_view_tools": (
        lambda st: setattr(st, "show_view_tools", True),
        lambda st: st.show_view_tools,
    ),
    "tool_size_step": (
        lambda st: setattr(st, "tool_size_step", 9),
        lambda st: st.tool_size_step,
    ),
    "shift_resize_aspect": (
        lambda st: setattr(st, "shift_resize_aspect", "current"),
        lambda st: st.shift_resize_aspect,
    ),
    "keys": (
        lambda st: setattr(st, "keybinds", {"edit-undo": "Ctrl+Alt+U"}),
        lambda st: st.keybinds,
    ),
    "secondary_keybinds": (
        # Not Ctrl+Alt+Z, which Undo Across Images ships on: a clash keeps the default.
        lambda st: setattr(st, "secondary_keybinds", {"edit-undo": "Ctrl+Alt+Y"}),
        lambda st: st.secondary_keybinds,
    ),
    "wheel": (
        _rebind_two_wheel_slots,
        lambda st: st.wheel_bindings,
    ),
    "constrain": (
        lambda st: st.set_constrain_modifier("alt"),
        lambda st: st.constrain_modifier,
    ),
    "favourites": (
        lambda st: setattr(st, "favourite_colours", ["#ff0000ff", "#00ff0080"]),
        lambda st: st.favourite_colours,
    ),
}


def _row_ids():
    return [row.name for table in transfer.TABLES.values() for row in table]


def _round_trip(tmp_path, set_on_a):
    a, b = _ini(tmp_path, "a"), _ini(tmp_path, "b")
    set_on_a(a)
    out = tmp_path / "out.daubed-settings.json"
    transfer.write_export(out, transfer.export_document(a))
    file = transfer.read(out)
    assert file.problems == ()
    transfer.apply_to_store(b, transfer.plan_import(b, file))
    # Reread b through a byte copy: a second QSettings on b's own path would
    # answer from Qt's in-process cache, which keeps the original types.
    assert b.flush() is True
    copy = tmp_path / "b-copy.ini"
    copy.write_bytes((tmp_path / "b.ini").read_bytes())
    return a, WindowSettings(QSettings(str(copy), QSettings.IniFormat))


@pytest.mark.parametrize("name", _row_ids())
def test_every_row_round_trips_from_one_store_to_another(tmp_path, name):
    """Through real ini files, which hand every value back as a string, so a
    value that only survives a dict store does not pass here."""
    rows = {row.name: row for table in transfer.TABLES.values() for row in table}
    row = rows[name]
    if row.section == PREFERENCES:
        sample = PREFERENCE_SAMPLES[name]
        assert sample != transfer.defaults()[name], "the sample must not be the default"
        a, b = _round_trip(tmp_path, lambda st: row.store_into(st, sample))
        assert row.read_from(b) == row.read_from(a) == sample
    else:
        set_on_a, get = OTHER_SAMPLES[name]
        a, b = _round_trip(tmp_path, set_on_a)
        assert get(a) != get(_ini(tmp_path, "fresh")), "the sample must not be the default"
        assert get(b) == get(a)


def test_importing_the_shift_resize_default_leaves_its_key_out_of_the_store(tmp_path):
    """Replace sends a setting the file leaves out to its default, and for
    this one the default is held by not storing it at all."""
    target = _memory()
    target.shift_resize_aspect = "current"
    file = transfer.read(_write(tmp_path, tools={"defaults": {}}))
    transfer.apply_to_store(target, transfer.plan_import(target, file))
    assert target.shift_resize_aspect == "original"
    assert not target.backend.contains(settings_module.KEY_SHIFT_RESIZE_ASPECT)


def test_a_fresh_store_exports_empty_sections_and_no_favourites():
    document = transfer.export_document(_memory())
    assert {key: document[key] for key in document if key not in ("exported_by",)} == {
        "format": transfer.FORMAT,
        "version": transfer.VERSION,
        PREFERENCES: {},
        TOOLS: {"defaults": {}},
        BINDINGS: {"keys": {}, "secondary_keybinds": {}},
    }


def test_present_but_empty_favourites_export_as_an_empty_list():
    store = _memory()
    store.favourite_colours = []
    assert transfer.export_document(store)[FAVOURITES] == []


def test_two_exports_of_one_state_are_byte_identical(tmp_path):
    store = _ini(tmp_path, "a")
    store.window_theme = "dim"
    store.keybinds = {"edit-undo": "Ctrl+Alt+U"}
    store.favourite_colours = ["#ff0000ff"]
    first, second = tmp_path / "1.json", tmp_path / "2.json"
    transfer.write_export(first, transfer.export_document(store))
    transfer.write_export(second, transfer.export_document(store))
    assert first.read_bytes() == second.read_bytes()


# ----------------------------------------------------------------------
# Refused whole
# ----------------------------------------------------------------------


def _raw(tmp_path, data: bytes):
    path = tmp_path / "raw.json"
    path.write_bytes(data)
    return path


def _valid(**extra) -> dict:
    return {"format": transfer.FORMAT, "version": transfer.VERSION, **extra}


@pytest.mark.parametrize(
    "data, needle",
    [
        (b"\xff\xfe{}", "UTF-8"),
        (b"{not json", "JSON"),
        (b"[1, 2]", "object"),
        (json.dumps(_valid(format="daubED theme")).encode(), "not a settings file"),
        (json.dumps(_valid(version=2)).encode(), "version 2"),
        (json.dumps(_valid(version=True)).encode(), "version True"),
        (json.dumps({"format": transfer.FORMAT}).encode(), "version None"),
        (json.dumps(_valid(preferences=[])).encode(), "'preferences' section"),
        (json.dumps(_valid(tools="x")).encode(), "'tools' section"),
        (json.dumps(_valid(bindings=1)).encode(), "'bindings' section"),
        (json.dumps(_valid(favourites={})).encode(), "'favourites' section"),
        (
            b'{"format": "daubED settings", "version": 1, "preferences": '
            b'{"onion_opacity": NaN}}',
            "NaN",
        ),
        (
            b'{"format": "daubED settings", "version": 1, "preferences": '
            b'{"onion_opacity": Infinity}}',
            "Infinity",
        ),
        (b'{"format": "daubED settings", "version": 1, "x": ' + b"9" * 5000 + b"}", "JSON"),
        (b"[" * 100_000 + b"]" * 100_000, "JSON"),
    ],
    ids=[
        "not-utf8",
        "not-json",
        "not-object",
        "wrong-format",
        "version-2",
        "version-bool",
        "no-version",
        "preferences-list",
        "tools-string",
        "bindings-number",
        "favourites-object",
        "nan",
        "infinity",
        "long-integer",
        "deep-nesting",
    ],
)
def test_a_file_that_is_not_a_settings_file_is_refused_whole(tmp_path, data, needle):
    with pytest.raises(SettingsFileError) as refused:
        transfer.read(_raw(tmp_path, data))
    assert needle in str(refused.value)


def test_the_size_is_checked_before_any_byte_is_read(tmp_path, monkeypatch):
    """Cap plus one byte, written small: the fixture is never large."""
    path = _raw(tmp_path, b" " * (transfer.MAX_FILE_BYTES + 1))
    real_open = open

    def refuse_open(*args, **kwargs):
        if args and str(args[0]) == str(path):
            raise AssertionError("read a file over the cap")
        return real_open(*args, **kwargs)

    monkeypatch.setattr("builtins.open", refuse_open)
    with pytest.raises(SettingsFileError, match="KiB"):
        transfer.read(path)


def test_a_byte_order_mark_is_accepted(tmp_path):
    path = _raw(tmp_path, b"\xef\xbb\xbf" + json.dumps(_valid(preferences={})).encode())
    assert transfer.read(path).held == (PREFERENCES,)


# ----------------------------------------------------------------------
# Skipped and reported
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, value, needle",
    [
        ("zoom_interpolation", "blurry", "not a value this build accepts"),
        ("levels_gamma_numbering", "gimp", "not a value this build accepts"),
        ("ruler_steps", "hexadecimal", "not a value this build accepts"),
        ("pixel_aspect", "6/0", "not a value this build accepts"),
        ("pixel_aspect", "9/2", "not a value this build accepts"),
        ("onion_opacity", 99, "not a value this build accepts"),
        ("tool_icon_size", True, "not a whole number"),
        ("confirm_discard", 1, "not true or false"),
        ("confirm_discard", "yes", "not true or false"),
        ("window_theme", "user:foo", "not a value this build accepts"),
        ("selection_shade_colour", "#ff", "not a value this build accepts"),
        ("default_primary_colour", "#abc", "not a value this build accepts"),
        ("default_primary_colour", "red", "not a value this build accepts"),
        ("new_image_size", [0, 10], "not a value this build accepts"),
        ("no_such_setting", 1, "unknown setting"),
    ],
    ids=[
        "unknown-enum",
        "unknown-gamma-numbering",
        "unknown-ruler-steps",
        "zero-width-pixel-aspect",
        "pixel-aspect-past-four",
        "out-of-range",
        "true-for-int",
        "one-for-bool",
        "string-for-bool",
        "user-theme-name",
        "bad-shade",
        "short-colour",
        "named-colour",
        "zero-size",
        "unknown-name",
    ],
)
def test_a_bad_preference_is_skipped_and_reported(tmp_path, name, value, needle):
    file = transfer.read(_write(tmp_path, preferences={name: value}))
    assert _problems_mention(file, name, needle), file.problems
    assert name not in file.values[PREFERENCES]


def test_an_unknown_top_level_key_is_reported_and_the_rest_reads(tmp_path):
    file = transfer.read(_write(tmp_path, preferences={"onion_wrap": True}, extra=1))
    assert _problems_mention(file, "Unknown key", "extra")
    assert file.values[PREFERENCES] == {"onion_wrap": True}


@pytest.mark.parametrize(
    "options, needle",
    [
        ({"size": "x"}, "not a value this build accepts"),
        ({"size": True}, "not a value this build accepts"),
        ({"size": 9999}, "not a value this build accepts"),
        ({"tip": 3}, "not a value this build accepts"),
        ({"no_such_option": 1}, "not an option this tool owns"),
    ],
    ids=["string-for-int", "true-for-int", "out-of-range", "int-for-choice", "unknown"],
)
def test_a_bad_tool_default_is_skipped_and_reported(tmp_path, options, needle):
    file = transfer.read(_write(tmp_path, tools={"defaults": {"brush": options}}))
    assert _problems_mention(file, "brush", needle), file.problems
    assert file.values[TOOLS]["defaults"] == {}


def test_an_oversized_pencil_default_is_reported_and_valid_fields_still_import(tmp_path):
    target = _memory()
    file = transfer.read(
        _write(
            tmp_path,
            preferences={"onion_wrap": True},
            tools={
                "defaults": {
                    "pencil": {"size": 19, "tip": "square", "spacing": 3},
                    "brush": {"size": 17, "hardness": 30},
                },
                "startup_tool": "pencil",
            },
        )
    )
    assert len(file.problems) == 1
    assert _problems_mention(file, "pencil", "size", "not a value this build accepts")
    accepted = {
        "pencil": {"tip": "square", "spacing": 3},
        "brush": {"size": 17, "hardness": 30},
    }
    assert file.values[TOOLS]["defaults"] == accepted
    plan = transfer.plan_import(target, file)
    assert not plan.sections[TOOLS].refused
    transfer.apply_to_store(target, plan)
    assert target.tool_defaults == accepted
    assert target.startup_tool == "pencil"
    assert target.onion_wrap is True


def test_a_colour_echo_clamps_each_channel_to_two_hex_digits():
    """Revert: format the channels unclamped (red: `#12C0000FF`)."""
    assert transfer._shown([300, 0, 0, 255]) == "#FF0000FF"
    assert transfer._shown([-4, 16, 255, 0]) == "#0010FF00"


def test_an_unknown_tools_unstorable_values_are_counted_naming_colours_as_storable(tmp_path):
    file = transfer.read(
        _write(tmp_path, tools={"defaults": {"no_such_tool": {"a": [1, 2], "b": [1, 2, 3, 4]}}})
    )
    assert _problems_mention(file, "no_such_tool", "1 values", "a flag or a colour")


def test_an_unbuilt_tool_option_is_skipped_and_reported(tmp_path, register_addon_tool):
    from daubed.tools.base import IntOption

    register_addon_tool(
        options_schema=lambda self: (
            IntOption("depth", "Depth", 0, 4, 2, unbuilt_reason="not yet"),
        )
    )
    file = transfer.read(_write(tmp_path, tools={"defaults": {"demo_addon": {"depth": 3}}}))
    assert _problems_mention(file, "demo_addon", "not available in this build")
    assert file.values[TOOLS]["defaults"] == {}


def test_a_colour_and_index_tool_default_export_and_import_back(tmp_path, register_addon_tool):
    """JSON writes a colour as a list, which never equals the option's tuple:
    an import must take it back rather than report it or plan a reset."""
    from daubed.core.options import ColourOption, IndexOption

    register_addon_tool(
        options_schema=lambda self: (
            ColourOption("tint", "Tint", (0, 0, 0, 255)),
            IndexOption("ink", "Ink", 0, 255, 0),
        )
    )
    source = _memory()
    source.tool_defaults = {"demo_addon": {"tint": (9, 8, 7, 255), "ink": 5}}
    out = tmp_path / "out.json"
    transfer.write_export(out, transfer.export_document(source))
    file = transfer.read(out)
    assert not file.problems, file.problems
    assert file.values[TOOLS]["defaults"] == {"demo_addon": {"tint": (9, 8, 7, 255), "ink": 5}}
    plan = transfer.plan_import(source, file)
    assert all(change.key[0] != "demo_addon" for change in plan.changes if change.kind == "tool")
    target = _memory()
    plan = transfer.plan_import(target, transfer.read(out))
    transfer.apply_to_store(target, plan)
    assert target.tool_defaults["demo_addon"] == {"tint": [9, 8, 7, 255], "ink": 5}


def test_the_shared_combine_mode_under_one_tool_is_reported_never_applied(tmp_path):
    """The live trap from the public `AGENTS.md`: the combine mode is declared
    and built on every selection tool, but none of them owns it, and a stored
    value under one tool's name would decide what all four get."""
    target = _memory()
    before = target.default_selection_mode
    path = _write(tmp_path, tools={"defaults": {"select": {"combine": "subtract"}}})
    file = transfer.read(path)
    assert _problems_mention(file, "select", "combine", "not an option this tool owns")
    assert file.values[TOOLS]["defaults"] == {}
    plan = transfer.plan_import(target, file)
    assert all(change.key != ("select", "combine") for change in plan.changes)
    transfer.apply_to_store(target, plan)
    assert target.default_selection_mode == before
    assert "select" not in target.tool_defaults


def test_bad_bindings_are_skipped_and_reported(tmp_path):
    file = transfer.read(
        _write(
            tmp_path,
            bindings={
                "keys": {"edit-undo": "Ctrl+Nonsense", "edit-redo": 5},
                "wheel": {"meta": "zoom", "ctrl": "spin"},
                "constrain": "meta",
            },
        )
    )
    assert _problems_mention(file, "constrain", "not shift, ctrl or alt")
    assert _problems_mention(file, "edit-undo", "not a key sequence")
    assert _problems_mention(file, "edit-redo", "not a key sequence")
    assert _problems_mention(file, "unknown wheel slot", "meta")
    assert _problems_mention(file, "wheel ctrl", "not a wheel action")
    assert file.values[BINDINGS] == {"keys": {}, "secondary_keybinds": {}, "wheel": {}}


def test_a_clashing_key_override_is_skipped_naming_the_holder(tmp_path):
    """Ctrl+Z is Undo's shipped key; a file giving it to New as well would
    leave Qt activating neither."""
    target = _memory()
    file = transfer.read(_write(tmp_path, bindings={"keys": {"file-new": "Ctrl+Z"}}))
    plan = transfer.plan_import(target, file)
    section = plan.sections[BINDINGS]
    undo = command_registry.by_id()["edit-undo"].label
    assert any("Ctrl+Z" in note and undo in note for note in section.notes), section.notes
    assert not section.refused
    assert all(change.key != "file-new" for change in section.changes)


@pytest.mark.parametrize(
    ("primary", "secondary"),
    [({"edit-commit": "Enter"}, {}), ({}, {"edit-commit": "Return"})],
)
@pytest.mark.parametrize("held", [{}, {"edit-commit": "Ctrl+K"}])
def test_a_key_duplicating_its_rows_own_default_round_trips_like_startup(
    tmp_path, primary, secondary, held
):
    """Named control: a stored key equal to its row's other shipped default
    loads quietly (`resolve` drops the default), so an export of it must
    import to the same store and live table, not back to the default."""
    source = _memory()
    source.keybinds, source.secondary_keybinds = primary, secondary
    path = tmp_path / "out.daubed-settings.json"
    transfer.write_export(path, transfer.export_document(source))
    target = _memory()
    if held:
        # The other slot holds an override of its own, which the file resets.
        if primary:
            target.secondary_keybinds = held
        else:
            target.keybinds = held
    plan = transfer.plan_import(target, transfer.read(path))
    section = plan.sections[BINDINGS]
    assert section.notes == () and not section.refused
    transfer.apply_to_store(target, plan)
    assert (target.keybinds, target.secondary_keybinds) == (primary, secondary)
    assert command_registry.resolve(target.keybinds, target.secondary_keybinds) == (
        command_registry.resolve(primary, secondary)
    )


def test_two_file_overrides_on_one_key_keep_only_one(tmp_path):
    target = _memory()
    keys = {"file-new": "Ctrl+Alt+K", "file-open": "Ctrl+Alt+K"}
    file = transfer.read(_write(tmp_path, bindings={"keys": keys}))
    plan = transfer.plan_import(target, file)
    section = plan.sections[BINDINGS]
    assert len(section.notes) == 1 and "Ctrl+Alt+K" in section.notes[0]
    landed = [change.key for change in section.changes if change.value == "Ctrl+Alt+K"]
    assert len(landed) == 1
    transfer.apply_to_store(target, plan)
    resolved, _ = command_registry.resolve(target.keybinds, target.secondary_keybinds)
    assert [cid for cid in keys if resolved[cid][0] == "Ctrl+Alt+K"] == landed


# Control: `_plan_bindings` naming commands by `label` says bare "Vertical": red.
def test_an_import_names_a_tiling_mode_with_its_submenu(tmp_path):
    keys = {"view-tile-h": "Ctrl+Alt+K", "view-tile-v": "Ctrl+Alt+K"}
    file = transfer.read(_write(tmp_path, bindings={"keys": keys}))
    section = transfer.plan_import(_memory(), file).sections[BINDINGS]
    assert section.notes == (
        "Tiling: Horizontal: Ctrl+Alt+K is already bound to Tiling: Vertical "
        "(primary), so it keeps its default",
    )
    assert [change.label for change in section.changes] == ["Tiling: Vertical primary key"]


def test_a_table_that_still_clashes_refuses_the_bindings_section(tmp_path, monkeypatch):
    """A default that changed between builds can collide with nothing in the
    file to skip. Faked here by giving New the same shipped key as Open."""
    real = command_registry.defaults

    def clashing_defaults():
        table = real()
        table["file-new"] = table["file-open"]
        return table

    monkeypatch.setattr(command_registry, "defaults", clashing_defaults)
    target = _memory()
    file = transfer.read(_write(tmp_path, bindings={"keys": {}}))
    plan = transfer.plan_import(target, file)
    assert plan.sections[BINDINGS].refused
    assert not plan.sections[BINDINGS].has_effect
    assert BINDINGS not in plan.restricted_to([BINDINGS]).sections


def test_a_theme_beside_a_window_theme_is_skipped(tmp_path):
    theme = {"format": "daubED theme", "version": 1, "name": "X", "colours": {"window": "#101010"}}
    file = transfer.read(
        _write(tmp_path, preferences={"window_theme": "dark"}, theme=theme)
    )
    assert file.theme is None
    assert _problems_mention(file, "Theme", "window_theme")
    assert file.values[PREFERENCES] == {"window_theme": "dark"}


def test_a_refused_theme_leaves_the_window_theme_alone(tmp_path):
    """With no window_theme beside it, a theme the file cannot hand over must
    not let Replace read the gap as "back to System"."""
    row = next(row for row in transfer.PREFERENCES_TABLE if row.name == "window_theme")
    target = _memory()
    row.store_into(target, "dark")
    file = transfer.read(
        _write(tmp_path, preferences={"onion_wrap": True}, theme={"format": "not a theme"})
    )
    assert file.theme is None
    assert _problems_mention(file, "Theme", "not a theme file", "left as it is")
    plan = transfer.plan_import(target, file)
    assert [change.key for change in plan.sections[PREFERENCES].changes] == ["onion_wrap"]
    transfer.apply_to_store(target, plan)
    assert row.read_from(target) == "dark"


def test_a_favourite_the_strip_cannot_hold_is_reported(tmp_path):
    file = transfer.read(
        _write(tmp_path, favourites=["#ff0000ff", "red", "#ff0000ff", "#00ff00ff"])
    )
    assert file.values[FAVOURITES] == {"favourites": ["#ff0000ff", "#00ff00ff"]}
    assert _problems_mention(file, "'red'", "#rrggbbaa")
    assert _problems_mention(file, "1 repeated")


def test_every_echoed_value_is_capped(tmp_path):
    long_value = "z" * 500
    file = transfer.read(_write(tmp_path, preferences={long_value: long_value}))
    assert all(long_value not in problem for problem in file.problems)


# ----------------------------------------------------------------------
# Entries this session cannot apply
# ----------------------------------------------------------------------


def test_unknown_commands_and_tools_are_stored_counted_and_never_applied(tmp_path):
    target = _memory()
    target.keybinds = {"macro-run-old": "Ctrl+Alt+1"}
    target.tool_defaults = {"gone_tool": {"width": 2}}
    path = _write(
        tmp_path,
        tools={"defaults": {"addon_tool": {"width": 5}}},
        bindings={"keys": {"macro-run-new": "Ctrl+Alt+2", "script-run-x": "Ctrl+Alt+3"}},
    )
    file = transfer.read(path)
    plan = transfer.plan_import(target, file)
    assert plan.kept_keys == {"macro-run-new": "Ctrl+Alt+2", "script-run-x": "Ctrl+Alt+3"}
    assert plan.kept_tools == {"addon_tool": {"width": 5}}
    assert any("2 bindings" in note for note in plan.sections[BINDINGS].notes)
    assert any("1 tool" in note for note in plan.sections[TOOLS].notes)
    assert all(change.key not in plan.kept_keys for change in plan.changes)
    transfer.apply_to_store(target, plan)
    # Kept under Replace: what the target had for things it cannot show.
    assert target.keybinds == {
        "macro-run-old": "Ctrl+Alt+1",
        "macro-run-new": "Ctrl+Alt+2",
        "script-run-x": "Ctrl+Alt+3",
    }
    assert target.tool_defaults == {"gone_tool": {"width": 2}, "addon_tool": {"width": 5}}


# ----------------------------------------------------------------------
# Replace semantics
# ----------------------------------------------------------------------


def test_a_setting_the_file_leaves_out_plans_to_its_default(tmp_path):
    target = _memory()
    target.onion_opacity = 70
    target.zoom_interpolation = "smooth"
    file = transfer.read(_write(tmp_path, preferences={"zoom_interpolation": "nearest"}))
    changes = {c.key: c for c in transfer.plan_import(target, file).changes}
    assert changes["onion_opacity"].value == settings_module.DEFAULT_ONION_OPACITY
    assert changes["onion_opacity"].to_default
    assert changes["zoom_interpolation"].value == "nearest"
    assert not changes["zoom_interpolation"].to_default


def test_an_empty_section_plans_the_whole_section_to_default(tmp_path):
    target = _memory()
    target.onion_wrap = True
    target.tool_icon_size = 32
    target.keybinds = {"edit-undo": "Ctrl+Alt+U"}
    target.set_wheel_binding("plain", "zoom")
    target.set_constrain_modifier("ctrl")
    _set_tool_default(target, "brush", "size", 21)
    target.startup_tool = "fill"
    file = transfer.read(_write(tmp_path, preferences={}, tools={}, bindings={}))
    plan = transfer.plan_import(target, file)
    assert all(plan.sections[name].empty for name in (PREFERENCES, TOOLS, BINDINGS))
    assert "resets" in plan.sections[PREFERENCES].count_line()
    assert all(change.to_default for change in plan.changes)
    transfer.apply_to_store(target, plan)
    fresh = _memory()
    for row in transfer.PREFERENCES_TABLE:
        assert row.read_from(target) == row.read_from(fresh), row.name
    assert command_registry.prune_to_overrides(target.keybinds, 0) == {}
    assert target.wheel_bindings == settings_module.DEFAULT_WHEEL_BINDINGS
    assert not target.backend.contains(settings_module.KEY_CONSTRAIN_MODIFIER)
    assert transfer.export_document(target)[TOOLS] == {"defaults": {}}


def test_unchecked_and_absent_sections_plan_nothing(tmp_path):
    target = _memory()
    target.onion_wrap = True
    target.keybinds = {"edit-undo": "Ctrl+Alt+U"}
    file = transfer.read(_write(tmp_path, preferences={}, bindings={}))
    assert file.held == (PREFERENCES, BINDINGS)
    plan = transfer.plan_import(target, file, [BINDINGS, TOOLS])
    assert set(plan.sections) == {BINDINGS}
    assert plan.restricted_to([PREFERENCES]).sections == {}
    full = transfer.plan_import(target, file)
    assert set(full.restricted_to([PREFERENCES]).sections) == {PREFERENCES}


def test_a_setting_equal_to_the_current_value_plans_no_change(tmp_path):
    target = _memory()
    target.window_theme = "dark"
    target.keybinds = {"edit-undo": "Ctrl+Alt+U"}
    file = transfer.read(
        _write(
            tmp_path,
            preferences={"window_theme": "dark"},
            bindings={"keys": {"edit-undo": "Ctrl+Alt+U"}},
        )
    )
    plan = transfer.plan_import(target, file)
    assert plan.changes == ()
    assert plan.sections[PREFERENCES].count_line() == "Preferences: no changes"
