"""The settings seam, exercised against a real ini file.

Never the default QSettings constructor: the real config directory is not
writable in every environment this suite runs in, and a session-shared file
would let one test's saved layout leak into the next.
"""

import contextlib
import hashlib
import json
import os
from pathlib import Path

import pytest
from PyQt5.QtCore import QByteArray, QSettings
from PyQt5.QtWidgets import QMainWindow, QToolBar

from daubed.core.favourites import FavouriteColours
from daubed.ui.settings import (
    DEFAULT_COLOUR_READOUT_MODE,
    DEFAULT_DEFAULT_PRIMARY_COLOUR,
    DEFAULT_DEFAULT_SECONDARY_COLOUR,
    DEFAULT_DOCUMENT_THUMBNAIL_SIZE,
    DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX,
    DEFAULT_FAVOURITE_COLUMNS,
    DEFAULT_FAVOURITE_ROWS,
    DEFAULT_LAYER_THUMBNAIL_SIZE,
    DEFAULT_NEW_IMAGE_HEIGHT,
    DEFAULT_NEW_IMAGE_WIDTH,
    DEFAULT_OPEN_ZOOM_MODE,
    DEFAULT_RECENT_LIMIT,
    DEFAULT_SELECTION_SHADE_COLOUR,
    DEFAULT_STARTUP_TOOL,
    DEFAULT_WHEEL_BINDINGS,
    DEFAULT_ZOOM_INTERPOLATION,
    KEY_ADDON_CONFIRMED,
    KEY_COLOUR_READOUT_MODE,
    KEY_CONFIRM_DISCARD,
    KEY_DEFAULT_PRIMARY_COLOUR,
    KEY_DEFAULT_SECONDARY_COLOUR,
    KEY_DEFAULT_SELECTION_MODE,
    KEY_DOCK_HEIGHTS,
    KEY_DOCUMENT_GROUPS,
    KEY_DOCUMENT_THUMBNAIL_SIZE,
    KEY_DOOM_PICTURE_TRANSPARENT_INDEX,
    KEY_FAVOURITE_COLOURS,
    KEY_FAVOURITE_COLUMNS,
    KEY_FAVOURITE_ROWS,
    KEY_GEOMETRY,
    KEY_KEEP_FAVOURITES,
    KEY_KEYBINDS,
    KEY_KEYBINDS_SECONDARY,
    KEY_LAST_NEW_IMAGE_HEIGHT,
    KEY_LAST_NEW_IMAGE_INDEXED,
    KEY_LAST_NEW_IMAGE_WHITE_BACKGROUND,
    KEY_LAST_NEW_IMAGE_WIDTH,
    KEY_LAYER_THUMBNAIL_SIZE,
    KEY_NEW_IMAGE_OPEN_ON_LAST,
    KEY_NEW_IMAGE_SKIP_DIALOG,
    KEY_ONION_AFTER,
    KEY_ONION_BEFORE,
    KEY_ONION_OPACITY,
    KEY_ONION_TINT,
    KEY_ONION_WRAP,
    KEY_OPEN_TAGGED_PROFILE,
    KEY_OPEN_ZOOM_MODE,
    KEY_PALETTE_PREVIEW,
    KEY_RECENT,
    KEY_RECENT_COMMANDS,
    KEY_RECENT_LIMIT,
    KEY_REFERENCE,
    KEY_REOPEN_ACTIVATES_EXISTING,
    KEY_SCRIPT_CONFIRMED,
    KEY_SELECTION_SHADE_COLOUR,
    KEY_SHOW_BRUSH_OUTLINE,
    KEY_SHOW_RULERS,
    KEY_SHOW_TOOL_ICON_CURSOR,
    KEY_SLICER_ALIGN,
    KEY_SLICER_CELL_HEIGHT,
    KEY_SLICER_CELL_WIDTH,
    KEY_SLICER_COLUMNS,
    KEY_SLICER_MARGIN_X,
    KEY_SLICER_MARGIN_Y,
    KEY_SLICER_MERGE,
    KEY_SLICER_MODE,
    KEY_SLICER_ROWS,
    KEY_SLICER_SKIP_EMPTY,
    KEY_SLICER_SPACING_X,
    KEY_SLICER_SPACING_Y,
    KEY_SPRITE_CHECK_RULES,
    KEY_STARTUP_TOOL,
    KEY_STATE,
    KEY_TILING_LATTICE,
    KEY_TOOL_DEFAULTS,
    KEY_WHEEL_ALT,
    KEY_WHEEL_CTRL,
    KEY_WHEEL_PLAIN,
    KEY_WHEEL_SHIFT,
    KEY_ZOOM_INTERPOLATION,
    MAX_RECENT_LIMIT,
    OPEN_TAGGED_PROFILE_MODES,
    OPEN_ZOOM_MODES,
    STATE_VERSION,
    TOOLBAR_LABEL_MODES,
    USER_WINDOW_THEME_PREFIX,
    WHEEL_ACTIONS,
    WINDOW_THEMES,
    ZOOM_INTERPOLATION_MODES,
    NewImageAnswer,
    SlicerGrid,
    SlicerMode,
    TilingLattice,
    WindowSettings,
)


@pytest.fixture
def ini(tmp_path):
    return tmp_path / "daubED.ini"


def settings_over(path) -> WindowSettings:
    return WindowSettings(QSettings(str(path), QSettings.IniFormat))


@pytest.fixture
def settings(ini):
    return settings_over(ini)


@pytest.fixture
def laid_out_window(qapp):
    """A window with something worth saving: a named toolbar, hidden."""
    window = QMainWindow()
    window.setObjectName("TestWindow")
    toolbar = QToolBar("Test")
    toolbar.setObjectName("TestToolBar")
    window.addToolBar(toolbar)
    yield window
    window.close()
    window.deleteLater()


# ----------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------


def test_an_absent_file_yields_defaults_rather_than_an_error(settings):
    assert settings.recent_files() == []
    assert settings.toolbar_label_mode == "auto"
    assert settings.default_palette_sort_mode == "index"
    assert settings.zoom_interpolation == "auto"
    assert settings.hidpi_mode == "auto"
    assert settings.colour_readout_mode == "rgb"
    assert settings.keybinds == {}
    assert settings.secondary_keybinds == {}
    assert settings.open_indexed_as_truecolour is False
    assert settings.open_indexed_native_as_truecolour is False
    assert settings.open_tagged_profile == "keep"
    assert settings.new_image_size == (
        DEFAULT_NEW_IMAGE_WIDTH,
        DEFAULT_NEW_IMAGE_HEIGHT,
    )
    assert settings.new_image_white_background is True
    assert settings.new_image_skip_dialog is False
    assert settings.new_image_open_on_last is False
    assert settings.last_new_image is None
    assert settings.confirm_discard is True
    assert settings.reopen_activates_existing is False
    assert settings.show_brush_outline is True
    assert settings.show_tool_icon_cursor is True
    assert settings.show_rulers is False
    assert settings.ruler_steps == "decimal"
    assert settings.wrap_tool_options is True
    assert settings.document_thumbnail_size == DEFAULT_DOCUMENT_THUMBNAIL_SIZE
    assert settings.layer_thumbnail_size == DEFAULT_LAYER_THUMBNAIL_SIZE
    assert settings.wheel_bindings == DEFAULT_WHEEL_BINDINGS
    assert settings.favourite_rows == DEFAULT_FAVOURITE_ROWS == 2
    assert settings.favourite_columns == DEFAULT_FAVOURITE_COLUMNS == 16


def test_a_corrupt_file_yields_defaults(ini):
    ini.write_text("this is not an ini file\x00\x01 [[[")
    settings = settings_over(ini)
    assert settings.recent_files() == []
    assert settings.toolbar_label_mode == "auto"
    assert settings.zoom_interpolation == "auto"


_JSON_READERS = {
    KEY_RECENT: lambda s: s.recent_files(),
    KEY_RECENT_COMMANDS: lambda s: s.recent_commands(),
    KEY_PALETTE_PREVIEW: lambda s: s.palette_preview,
    KEY_REFERENCE: lambda s: s.reference,
    KEY_SPRITE_CHECK_RULES: lambda s: s.sprite_check_rules,
    KEY_TILING_LATTICE: lambda s: s.tiling_lattice,
    KEY_FAVOURITE_COLOURS: lambda s: s.favourite_colours,
    KEY_TOOL_DEFAULTS: lambda s: s.tool_defaults,
    KEY_DOCUMENT_GROUPS: lambda s: s.document_groups,
    KEY_KEYBINDS: lambda s: s.keybinds,
    KEY_KEYBINDS_SECONDARY: lambda s: s.secondary_keybinds,
    KEY_ADDON_CONFIRMED: lambda s: s.confirmed_addons,
    KEY_SCRIPT_CONFIRMED: lambda s: s.confirmed_scripts,
}


@pytest.mark.parametrize("key", list(_JSON_READERS))
def test_deeply_nested_json_reads_as_an_absent_key(tmp_path, key):
    """`json.loads` raises `RecursionError`, not `ValueError`, on deep
    nesting, so a getter catching only the latter let a damaged value fail
    every launch from `MainWindow.__init__`."""
    read = _JSON_READERS[key]
    expected = read(settings_over(tmp_path / "empty.ini"))
    damaged = tmp_path / "damaged.ini"
    raw = QSettings(str(damaged), QSettings.IniFormat)
    raw.setValue(key, "[" * 100_000)
    raw.sync()

    assert read(settings_over(damaged)) == expected


def test_restoring_from_an_absent_file_applies_nothing(settings, laid_out_window):
    assert settings.restore_window(laid_out_window) is False


# ----------------------------------------------------------------------
# Round-trips
# ----------------------------------------------------------------------


def test_every_preference_round_trips_through_a_real_file(ini):
    written = settings_over(ini)
    written.toolbar_label_mode = "text-only"
    written.zoom_interpolation = "nearest"
    written.hidpi_mode = "1x"
    written.colour_readout_mode = "hsv"
    written.keybinds = {"file-open": "Ctrl+E"}
    written.secondary_keybinds = {"file-open": "Ctrl+Alt+O"}
    written.open_indexed_as_truecolour = True
    written.open_indexed_native_as_truecolour = True
    written.new_image_size = (320, 240)
    written.new_image_white_background = False
    written.new_image_skip_dialog = True
    written.new_image_open_on_last = True
    written.last_new_image = NewImageAnswer((64, 48), False, True)
    written.confirm_discard = False
    written.reopen_activates_existing = True
    written.show_brush_outline = False
    written.show_tool_icon_cursor = False
    written.show_rulers = True
    written.ruler_steps = "binary"
    written.wrap_tool_options = False
    written.default_selection_mode = "union"
    written.startup_tool = "wand"
    written.window_theme = "dark"
    written.default_palette_sort_mode = "saturation"
    written.confirmed_addons = {("/addons/thing.py", "d1ge5t")}
    written.document_thumbnail_size = 96
    written.layer_thumbnail_size = 48
    written.set_wheel_binding("plain", "zoom")
    written.set_wheel_binding("ctrl", "scroll-horizontal")
    written.set_wheel_binding("shift", "scroll-vertical")
    written.set_wheel_binding("alt", "zoom")
    written.slicer_grid = SlicerGrid(
        SlicerMode.DETECT, (16, 24), (4, 2), (1, 2), (3, 4), False, 7, "centre"
    )
    written.tiling_lattice = TilingLattice(16, 24, 8, 3, 2)
    written.note_recent(ini)
    assert written.flush() is True

    read = settings_over(ini)
    assert read.window_theme == "dark"
    assert read.default_palette_sort_mode == "saturation"
    assert read.document_thumbnail_size == 96
    assert read.layer_thumbnail_size == 48
    assert read.wheel_bindings == {
        "plain": "zoom",
        "ctrl": "scroll-horizontal",
        "shift": "scroll-vertical",
        "alt": "zoom",
    }
    assert read.toolbar_label_mode == "text-only"
    assert read.zoom_interpolation == "nearest"
    assert read.hidpi_mode == "1x"
    assert read.colour_readout_mode == "hsv"
    assert read.keybinds == {"file-open": "Ctrl+E"}
    assert read.secondary_keybinds == {"file-open": "Ctrl+Alt+O"}
    assert read.open_indexed_as_truecolour is True
    assert read.open_indexed_native_as_truecolour is True
    assert read.new_image_size == (320, 240)
    assert read.new_image_white_background is False
    assert read.new_image_skip_dialog is True
    assert read.new_image_open_on_last is True
    assert read.last_new_image == NewImageAnswer((64, 48), False, True)
    assert read.confirm_discard is False
    assert read.reopen_activates_existing is True
    assert read.show_brush_outline is False
    assert read.show_tool_icon_cursor is False
    assert read.show_rulers is True
    assert read.ruler_steps == "binary"
    assert read.wrap_tool_options is False
    assert read.default_selection_mode == "union"
    assert read.startup_tool == "wand"
    assert read.confirmed_addons == {("/addons/thing.py", "d1ge5t")}
    assert read.slicer_grid == SlicerGrid(
        SlicerMode.DETECT, (16, 24), (4, 2), (1, 2), (3, 4), False, 7, "centre"
    )
    assert read.tiling_lattice == TilingLattice(16, 24, 8, 3, 2)
    assert read.recent_files() == [ini.resolve()]


def test_a_malformed_confirmed_addon_entry_is_dropped_rather_than_repaired(ini):
    """The cost of dropping one is a question asked again. The cost of
    keeping a malformed one is a file that runs without being asked about."""
    written = settings_over(ini)
    written.backend.setValue(
        "addons/confirmed", '[["/addons/ok.py", "digest"], ["/addons/short.py"], 7]'
    )
    assert written.flush() is True

    assert settings_over(ini).confirmed_addons == {("/addons/ok.py", "digest")}


def test_confirmed_addons_reads_back_as_a_set_the_loader_can_add_to(ini):
    """The loader adds accepted pairs to the set it is handed and the caller
    writes it back, so a read that returned a frozen or shared view would
    either raise mid-load or leak one run's answers into the next."""
    settings = settings_over(ini)
    first = settings.confirmed_addons
    first.add(("/addons/thing.py", "digest"))

    assert settings.confirmed_addons == set()


def test_a_non_positive_stored_new_image_size_falls_back_to_the_default(ini):
    """A hand-edited or corrupted ini file must degrade, never crash New."""
    written = settings_over(ini)
    written.new_image_size = (0, -5)
    written.flush()
    assert settings_over(ini).new_image_size == (
        DEFAULT_NEW_IMAGE_WIDTH,
        DEFAULT_NEW_IMAGE_HEIGHT,
    )


def test_new_image_skip_dialog_reads_false_back_from_the_ini_string_form(ini):
    """A later run sees the truthy string "false", so this must read via `_bool`.

    Written as the raw string because QSettings caches per file in one process,
    so writing `False` through the property would read back the cached bool.
    """
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_NEW_IMAGE_SKIP_DIALOG, "false")
    raw.sync()

    assert settings_over(ini).new_image_skip_dialog is False


def test_new_image_open_on_last_reads_false_back_from_the_ini_string_form(ini):
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_NEW_IMAGE_OPEN_ON_LAST, "false")
    raw.sync()

    assert settings_over(ini).new_image_open_on_last is False


def test_keep_favourites_defaults_on_and_reads_false_back_from_the_ini_string_form(ini):
    """Raw string for the reason the skip-dialog test above gives."""
    assert settings_over(ini).keep_favourites is True
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_KEEP_FAVOURITES, "false")
    raw.sync()

    assert settings_over(ini).keep_favourites is False


def test_the_last_new_image_reads_back_from_the_ini_string_form(ini):
    """Every field comes back from a later run as a string. An `indexed` read
    as the truthy "false" would stop the skip preference ever skipping."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_LAST_NEW_IMAGE_WIDTH, "32")
    raw.setValue(KEY_LAST_NEW_IMAGE_HEIGHT, "24")
    raw.setValue(KEY_LAST_NEW_IMAGE_WHITE_BACKGROUND, "false")
    raw.setValue(KEY_LAST_NEW_IMAGE_INDEXED, "false")
    raw.sync()

    assert settings_over(ini).last_new_image == NewImageAnswer((32, 24), False, False)


def test_an_unreadable_last_new_image_size_reads_as_no_answer(ini):
    """None, not a default: no answer opens the dialog rather than building an
    image at a size nobody chose."""
    written = settings_over(ini)
    written.backend.setValue(KEY_LAST_NEW_IMAGE_WIDTH, "nonsense")
    written.backend.setValue(KEY_LAST_NEW_IMAGE_HEIGHT, 24)
    assert written.last_new_image is None
    written.backend.setValue(KEY_LAST_NEW_IMAGE_WIDTH, 0)
    assert written.last_new_image is None


def test_writing_the_last_new_image_leaves_the_preferences_seed_alone(ini):
    written = settings_over(ini)
    written.last_new_image = NewImageAnswer((64, 48), False, False)
    written.flush()

    read = settings_over(ini)
    assert read.new_image_size == (DEFAULT_NEW_IMAGE_WIDTH, DEFAULT_NEW_IMAGE_HEIGHT)
    assert read.new_image_white_background is True


def test_a_nonsense_stored_thumbnail_size_falls_back_to_the_default(ini):
    """A hand-edited or corrupted ini file must degrade, never stop the
    strip building."""
    written = settings_over(ini)
    written.backend.setValue(KEY_DOCUMENT_THUMBNAIL_SIZE, "nonsense")
    written.flush()
    assert settings_over(ini).document_thumbnail_size == DEFAULT_DOCUMENT_THUMBNAIL_SIZE


def test_an_out_of_range_stored_thumbnail_size_falls_back_to_the_default(ini):
    """`MIN_`/`MAX_DOCUMENT_THUMBNAIL_SIZE` bound the setting, not just the
    dialog's spinbox: a value from an older or hand-edited build must still
    degrade rather than build an oversized strip."""
    written = settings_over(ini)
    written.backend.setValue(KEY_DOCUMENT_THUMBNAIL_SIZE, 500)
    written.flush()
    assert settings_over(ini).document_thumbnail_size == DEFAULT_DOCUMENT_THUMBNAIL_SIZE


def test_off_round_trips_as_a_layer_thumbnail_size(ini):
    """0 is outside the size range and still valid: it is Off, and a getter
    that range-checked it would silently turn thumbnails back on."""
    written = settings_over(ini)
    written.layer_thumbnail_size = 0
    written.flush()
    assert settings_over(ini).layer_thumbnail_size == 0


@pytest.mark.parametrize("stored", ["nonsense", 8, 65, 500, -3])
def test_an_invalid_stored_layer_thumbnail_size_falls_back_to_the_default(
    ini, stored
):
    """Between Off and the smallest size is as invalid as above the largest."""
    written = settings_over(ini)
    written.backend.setValue(KEY_LAYER_THUMBNAIL_SIZE, stored)
    written.flush()
    assert settings_over(ini).layer_thumbnail_size == DEFAULT_LAYER_THUMBNAIL_SIZE


def test_the_layer_thumbnail_setter_clamps_and_keeps_off(ini):
    settings = settings_over(ini)
    settings.layer_thumbnail_size = 8
    assert settings.layer_thumbnail_size == 16
    settings.layer_thumbnail_size = 200
    assert settings.layer_thumbnail_size == 64
    settings.layer_thumbnail_size = -1
    assert settings.layer_thumbnail_size == 0


def test_a_stored_true_open_as_truecolour_reads_back_as_true(ini):
    """The direction that matters for a preference defaulting to False: a lost
    write reads as the default and looks like nothing happened."""
    written = settings_over(ini)
    written.open_indexed_as_truecolour = True
    written.flush()
    assert settings_over(ini).open_indexed_as_truecolour is True


def test_a_stored_false_does_not_read_back_as_true(ini):
    """The ini format carries no type information, so a bool comes back as the
    string "true"/"false", and every non-empty string is truthy."""
    written = settings_over(ini)
    written.confirm_discard = False
    written.flush()
    assert ini.read_text().lower().count("false") >= 1
    assert settings_over(ini).confirm_discard is False


def test_a_stored_true_reopen_activates_existing_reads_back_as_true(ini):
    """The lost-write direction for a preference defaulting to False."""
    written = settings_over(ini)
    written.reopen_activates_existing = True
    written.flush()
    assert settings_over(ini).reopen_activates_existing is True


def test_reopen_activates_existing_reads_false_back_from_the_ini_string_form(ini):
    """A later run sees the truthy string "false", so this must read via `_bool`.

    Written as the raw string because QSettings caches per file in one process,
    so writing `False` through the property would read back the cached bool.
    """
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_REOPEN_ACTIVATES_EXISTING, "false")
    raw.sync()

    assert settings_over(ini).reopen_activates_existing is False


def test_two_views_over_one_file_see_each_others_writes_after_a_flush(ini):
    first = settings_over(ini)
    second = settings_over(ini)
    first.toolbar_label_mode = "icons-only"
    first.flush()
    second.backend.sync()
    assert second.toolbar_label_mode == "icons-only"


def test_an_unknown_label_mode_is_rejected_on_write_and_ignored_on_read(settings):
    with pytest.raises(ValueError):
        settings.toolbar_label_mode = "interpretive-dance"
    settings.backend.setValue("ui/toolbar_label_mode", "interpretive-dance")
    assert settings.toolbar_label_mode == "auto"


def test_window_theme_defaults_to_system(settings):
    assert settings.window_theme == "system"


def test_the_tool_icon_size_round_trips(ini):
    from daubed.ui.settings import DEFAULT_TOOL_ICON_SIZE, TOOL_ICON_SIZES

    assert settings_over(ini).tool_icon_size == DEFAULT_TOOL_ICON_SIZE
    for size in TOOL_ICON_SIZES:
        written = settings_over(ini)
        written.tool_icon_size = size
        written.flush()
        assert settings_over(ini).tool_icon_size == size


def test_an_unknown_tool_icon_size_is_rejected_on_write_and_clamped_on_read(settings):
    from daubed.ui.settings import DEFAULT_TOOL_ICON_SIZE

    with pytest.raises(ValueError):
        settings.tool_icon_size = 19
    settings.backend.setValue("ui/tool_icon_size", 19)
    assert settings.tool_icon_size == DEFAULT_TOOL_ICON_SIZE
    settings.backend.setValue("ui/tool_icon_size", "not a number")
    assert settings.tool_icon_size == DEFAULT_TOOL_ICON_SIZE


def test_a_stored_tool_icon_size_read_back_as_a_string_still_matches(ini):
    """An ini-backed integer comes back as `"24"`. Compared without the
    conversion it matches no member of `TOOL_ICON_SIZES`, so every restart
    would silently land on the default and the preference would look like it
    was not being saved at all.

    Written through a second view over the same file rather than the same
    one, because a `QSettings` instance answers a read from its own
    in-process cache and would hand back the `int` it was given.
    """
    written = settings_over(ini)
    written.tool_icon_size = 32
    written.flush()
    assert settings_over(ini).tool_icon_size == 32


def test_window_theme_round_trips(ini):
    written = settings_over(ini)
    written.window_theme = "dark"
    written.flush()
    assert settings_over(ini).window_theme == "dark"


def test_an_unknown_window_theme_is_rejected_on_write_and_ignored_on_read(settings):
    with pytest.raises(ValueError):
        settings.window_theme = "sepia"
    settings.backend.setValue("ui/window_theme", "sepia")
    assert settings.window_theme == "system"


def test_an_imported_theme_name_round_trips_whether_or_not_its_file_exists(ini):
    """Only the window can tell whether the file is there, and the name has
    to survive a start without it for the theme to come back."""
    written = settings_over(ini)
    written.window_theme = "user:blue-fire"
    written.flush()
    assert settings_over(ini).window_theme == "user:blue-fire"


@pytest.mark.parametrize("value", ("user:", ["user:a", "b"], ["dark"]))
def test_a_mangled_stored_window_theme_reads_as_the_default(settings, value):
    settings.backend.setValue("ui/window_theme", value)
    assert settings.window_theme == "system"


def test_a_prefix_with_no_stem_is_refused_on_write(settings):
    with pytest.raises(ValueError):
        settings.window_theme = "user:"


def test_default_palette_sort_mode_defaults_to_index(settings):
    assert settings.default_palette_sort_mode == "index"


def test_default_palette_sort_mode_round_trips(ini):
    written = settings_over(ini)
    written.default_palette_sort_mode = "hue"
    written.flush()
    assert settings_over(ini).default_palette_sort_mode == "hue"


def test_a_compound_palette_sort_mode_round_trips(ini):
    """The `+` in the id must survive the ini backend untouched."""
    written = settings_over(ini)
    written.default_palette_sort_mode = "hue+luminance"
    written.flush()
    assert settings_over(ini).default_palette_sort_mode == "hue+luminance"


def test_an_unknown_palette_sort_mode_is_rejected_on_write_and_ignored_on_read(
    settings,
):
    with pytest.raises(ValueError):
        settings.default_palette_sort_mode = "frequency"
    settings.backend.setValue("view/default_palette_sort_mode", "frequency")
    assert settings.default_palette_sort_mode == "index"


def test_window_themes_agrees_with_the_theme_registry():
    """Duplicated deliberately (this module must not import Qt colour
    handling) and guarded here so the two cannot silently drift apart."""
    from daubed.ui import themes

    assert WINDOW_THEMES == themes.NAMES
    assert USER_WINDOW_THEME_PREFIX == themes.USER_PREFIX


# ----------------------------------------------------------------------
# Recent files
# ----------------------------------------------------------------------


def test_recent_files_are_most_recent_first_and_de_duplicated(tmp_path, settings):
    paths = []
    for name in ("a.png", "b.png", "c.png"):
        path = tmp_path / name
        path.write_bytes(b"")
        paths.append(path)

    for path in paths:
        settings.note_recent(path)
    settings.note_recent(paths[0])

    assert settings.recent_files() == [
        paths[0].resolve(),
        paths[2].resolve(),
        paths[1].resolve(),
    ]


def _note(settings, tmp_path, count: int) -> list:
    paths = []
    for index in range(count):
        path = tmp_path / f"{index}.png"
        path.write_bytes(b"")
        settings.note_recent(path)
        paths.append(path.resolve())
    return paths


def test_recent_files_are_capped_at_the_default(tmp_path, settings):
    _note(settings, tmp_path, DEFAULT_RECENT_LIMIT + 5)
    assert len(settings.recent_files()) == DEFAULT_RECENT_LIMIT


def test_the_store_keeps_up_to_the_ceiling(tmp_path, settings):
    _note(settings, tmp_path, MAX_RECENT_LIMIT + 5)
    assert len(json.loads(settings.backend.value(KEY_RECENT))) == MAX_RECENT_LIMIT


def test_the_cap_follows_the_preference_and_lowering_it_forgets_nothing(
    tmp_path, settings
):
    paths = _note(settings, tmp_path, 5)
    settings.recent_limit = 3
    assert settings.recent_files() == paths[::-1][:3]
    settings.recent_limit = 5
    assert settings.recent_files() == paths[::-1]


def test_reading_the_list_checks_no_more_files_than_it_shows(
    tmp_path, settings, monkeypatch
):
    """Each `exists()` can hang on a dropped network share, so a menu open
    must stop at the cap rather than check all of the stored entries."""
    _note(settings, tmp_path, MAX_RECENT_LIMIT)
    settings.recent_limit = 3
    real_exists = Path.exists
    calls = []

    def counting_exists(self, *args, **kwargs):
        calls.append(self)
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", counting_exists)
    assert len(settings.recent_files()) == 3
    assert len(calls) == 3


def test_a_vanished_file_lets_the_next_stored_one_move_up(tmp_path, settings):
    paths = _note(settings, tmp_path, 4)
    settings.recent_limit = 2
    paths[3].unlink()
    assert settings.recent_files() == [paths[2], paths[1]]


def test_at_limit_zero_nothing_is_recorded_or_shown_and_the_store_is_kept(
    tmp_path, settings
):
    paths = _note(settings, tmp_path, 2)
    settings.recent_limit = 0
    extra = tmp_path / "extra.png"
    extra.write_bytes(b"")
    settings.note_recent(extra)
    assert settings.recent_files() == []
    assert settings.has_stored_recent() is True
    assert [Path(p) for p in json.loads(settings.backend.value(KEY_RECENT))] == paths[::-1]


def test_the_recent_limit_setter_clamps(settings):
    settings.recent_limit = -1
    assert settings.recent_limit == 0
    settings.recent_limit = 99
    assert settings.recent_limit == MAX_RECENT_LIMIT


@pytest.mark.parametrize("stored", ["garbage", "31", "-1", "2.5"])
def test_a_bad_stored_recent_limit_reads_as_the_default(settings, stored):
    settings.backend.setValue(KEY_RECENT_LIMIT, stored)
    assert settings.recent_limit == DEFAULT_RECENT_LIMIT


def test_a_recent_file_that_no_longer_exists_is_not_offered(tmp_path, settings):
    """Pruned on read, not on write: a file can be deleted or unmounted while
    the program is running."""
    gone = tmp_path / "gone.png"
    gone.write_bytes(b"")
    settings.note_recent(gone)
    assert settings.recent_files() == [gone.resolve()]
    gone.unlink()
    assert settings.recent_files() == []


def test_a_path_containing_a_comma_survives(tmp_path, settings):
    """The ini backend joins a string list with commas, so a list would split
    this into two entries. Stored as JSON for exactly this reason."""
    odd = tmp_path / "a,b.png"
    odd.write_bytes(b"")
    settings.note_recent(odd)
    settings.flush()
    assert settings.recent_files() == [odd.resolve()]


def test_a_corrupt_recent_entry_yields_an_empty_list(settings):
    settings.backend.setValue(KEY_RECENT, "{not json")
    assert settings.recent_files() == []


def test_clearing_recent_files_empties_the_list(tmp_path, settings):
    path = tmp_path / "a.png"
    path.write_bytes(b"")
    settings.note_recent(path)
    settings.clear_recent()
    assert settings.recent_files() == []
    assert json.loads(settings.backend.value(KEY_RECENT)) == []


# ----------------------------------------------------------------------
# Window layout
# ----------------------------------------------------------------------


def test_a_saved_layout_is_reapplied(ini, laid_out_window, qapp):
    laid_out_window.resize(842, 631)
    laid_out_window.findChild(QToolBar).hide()
    assert settings_over(ini).save_window(laid_out_window) is True

    rebuilt = QMainWindow()
    rebuilt.setObjectName("TestWindow")
    toolbar = QToolBar("Test")
    toolbar.setObjectName("TestToolBar")
    rebuilt.addToolBar(toolbar)
    try:
        assert settings_over(ini).restore_window(rebuilt) is True
        assert rebuilt.size().width() == 842
        assert rebuilt.size().height() == 631
        assert toolbar.isVisible() is False
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_a_corrupt_state_blob_yields_defaults_rather_than_an_exception(
    ini, laid_out_window
):
    settings = settings_over(ini)
    settings.backend.setValue(KEY_STATE, QByteArray(b"\x00\x01truncated"))
    settings.backend.setValue(KEY_GEOMETRY, QByteArray(b"nonsense"))
    assert settings.restore_window(laid_out_window) is False


def test_a_state_blob_stored_as_a_plain_string_is_ignored(ini, laid_out_window):
    """A hand-edited ini, or one written by a different Qt build, can put a
    string where a blob belongs. Handing that to `restoreGeometry` raises out
    of the C++ binding, which would take the window down over a config file."""
    settings = settings_over(ini)
    settings.backend.setValue(KEY_GEOMETRY, "not-a-blob")
    settings.backend.setValue(KEY_STATE, "not-a-blob either")
    assert settings.restore_window(laid_out_window) is False


def test_a_state_blob_from_another_version_is_rejected_wholesale(
    ini, laid_out_window
):
    """Not partially applied. A stale layout from a build with fewer docks
    would otherwise restore "successfully" and silently swallow the new
    ones."""
    settings = settings_over(ini)
    settings.backend.setValue(
        KEY_STATE, laid_out_window.saveState(STATE_VERSION + 1)
    )
    assert laid_out_window.restoreState(
        settings.backend.value(KEY_STATE), STATE_VERSION
    ) is False
    assert settings.restore_window(laid_out_window) is False


@contextlib.contextmanager
def _a_directory_at_the_file(locked, ini):
    """Blocks the write on every OS."""
    ini.mkdir()
    yield


@contextlib.contextmanager
def _a_read_only_directory(locked, ini):
    """POSIX only: Windows ignores a directory's read-only bit."""
    locked.chmod(0o500)
    try:
        yield
    finally:
        locked.chmod(0o700)


UNWRITABLE_CAUSES = [_a_directory_at_the_file] + (
    [_a_read_only_directory] if os.name == "posix" else []
)


@pytest.mark.parametrize("block", UNWRITABLE_CAUSES, ids=lambda f: f.__name__.strip("_"))
def test_an_unwritable_directory_degrades_quietly(tmp_path, laid_out_window, block):
    """A locked-down account, a full disk or a read-only container. Losing a
    saved layout is an annoyance; refusing to start is not acceptable."""
    locked = tmp_path / "locked"
    locked.mkdir()
    ini = locked / "daubED.ini"
    settings = settings_over(ini)
    with block(locked, ini):
        assert settings.save_window(laid_out_window) is False


def test_the_state_version_is_declared_and_used(ini, laid_out_window):
    """Bumping it is the only thing that stops a stale layout from silently
    dropping docks a later version adds."""
    settings = settings_over(ini)
    settings.save_window(laid_out_window)
    blob = settings.backend.value(KEY_STATE)
    assert laid_out_window.restoreState(blob, STATE_VERSION) is True
    assert laid_out_window.restoreState(blob, STATE_VERSION + 1) is False


# ----------------------------------------------------------------------
# Dock height records
# ----------------------------------------------------------------------

TOOLS_RECORD = {"target": 331, "neighbour_target": 285, "dock": 170, "column": 317}
LAYERS_RECORD = {"target": 411, "neighbour_target": 205, "dock": 188, "column": 317}


def _write_dock_heights(settings, window, raw) -> None:
    """Save the layout, then store `raw(digest)` as the record, `digest`
    being the saved blob's real one."""
    settings.save_window(window)
    digest = hashlib.sha1(bytes(settings.backend.value(KEY_STATE))).hexdigest()
    settings.backend.setValue(KEY_DOCK_HEIGHTS, raw(digest))


def _docks(docks: dict):
    return lambda digest: json.dumps({"state": digest, "docks": docks})


def test_dock_height_records_round_trip(ini, laid_out_window):
    docks = {"ToolsPanel": TOOLS_RECORD, "LayersPanel": LAYERS_RECORD}
    assert settings_over(ini).save_window(laid_out_window, docks) is True
    assert settings_over(ini).dock_heights() == docks


def test_an_absent_dock_height_record_reads_as_empty(settings, laid_out_window):
    settings.save_window(laid_out_window)
    assert settings.dock_heights() == {}


@pytest.mark.parametrize("empty", [None, {}], ids=["none", "empty"])
def test_saving_with_no_dock_heights_removes_the_stored_record(
    settings, laid_out_window, empty
):
    settings.save_window(laid_out_window, {"ToolsPanel": TOOLS_RECORD})
    assert settings.backend.contains(KEY_DOCK_HEIGHTS)
    settings.save_window(laid_out_window, empty)
    assert not settings.backend.contains(KEY_DOCK_HEIGHTS)
    assert settings.dock_heights() == {}


def test_a_dock_height_record_beside_a_rewritten_blob_is_ignored(
    settings, laid_out_window
):
    """An older build that does not know the record rewrites the blob and
    leaves the record behind; seeding it would undo the split saved since."""
    settings.save_window(laid_out_window, {"ToolsPanel": TOOLS_RECORD})
    laid_out_window.findChild(QToolBar).hide()
    settings.backend.setValue(KEY_STATE, laid_out_window.saveState(STATE_VERSION))
    assert settings.dock_heights() == {}


MALFORMED_DOCK_HEIGHTS = {
    # A hand edit with a comma comes back from the ini as a list.
    "list": lambda digest: ["a list", "from a comma"],
    "number": lambda digest: 7,
    "not-json": lambda digest: "{not json",
    "json-list": lambda digest: json.dumps(["not", "an", "object"]),
    "no-state": lambda digest: json.dumps({"docks": {"ToolsPanel": TOOLS_RECORD}}),
    "state-not-text": lambda digest: json.dumps(
        {"state": 5, "docks": {"ToolsPanel": TOOLS_RECORD}}
    ),
    "state-mismatch": lambda digest: json.dumps(
        {"state": "0" * 40, "docks": {"ToolsPanel": TOOLS_RECORD}}
    ),
    "docks-list": lambda digest: json.dumps({"state": digest, "docks": ["ToolsPanel"]}),
    "no-docks": lambda digest: json.dumps({"state": digest}),
}


@pytest.mark.parametrize("raw", MALFORMED_DOCK_HEIGHTS.values(), ids=MALFORMED_DOCK_HEIGHTS)
def test_a_malformed_dock_height_record_reads_as_empty(settings, laid_out_window, raw):
    _write_dock_heights(settings, laid_out_window, raw)
    assert settings.dock_heights() == {}


def test_the_malformed_record_table_starts_from_one_that_reads(settings, laid_out_window):
    """So each row above fails for its own fault, not for the helper's."""
    _write_dock_heights(settings, laid_out_window, _docks({"ToolsPanel": TOOLS_RECORD}))
    assert settings.dock_heights() == {"ToolsPanel": TOOLS_RECORD}


@pytest.mark.parametrize(
    "change",
    [
        {"column": None},
        {"target": True},
        {"dock": 170.0},
        {"dock": "170"},
        {"neighbour_target": 0},
        {"target": -5},
        {"column": 100001},
        {"dock": 318},
        {"target": 60000, "neighbour_target": 50000},
    ],
    ids=[
        "missing", "bool", "float", "text", "zero", "negative", "over-limit",
        "dock-taller-than-column", "targets-over-limit",
    ],
)
def test_a_malformed_dock_height_entry_is_dropped_alone(settings, laid_out_window, change):
    bad = {**TOOLS_RECORD, **change}
    bad = {key: value for key, value in bad.items() if value is not None}
    _write_dock_heights(
        settings, laid_out_window, _docks({"ToolsPanel": bad, "LayersPanel": LAYERS_RECORD})
    )
    assert settings.dock_heights() == {"LayersPanel": LAYERS_RECORD}


def test_a_dock_height_entry_keeps_only_its_four_fields(settings, laid_out_window):
    extra = {**TOOLS_RECORD, "note": "hand edited"}
    _write_dock_heights(settings, laid_out_window, _docks({"ToolsPanel": extra}))
    assert settings.dock_heights() == {"ToolsPanel": TOOLS_RECORD}


def test_auto_is_a_label_mode(settings):
    """The resolution of "auto" belongs at the call site, which knows whether
    an icon set is installed; this module has no business importing one."""
    assert "auto" in TOOLBAR_LABEL_MODES
    assert settings.toolbar_label_mode == "auto"


# ----------------------------------------------------------------------
# Tool defaults
# ----------------------------------------------------------------------


def test_tool_defaults_round_trip_as_nested_data(settings):
    """Stored as JSON rather than as QSettings values for the reason the
    recent list is: the ini backend has no nested type at all, and tool
    options are exactly the nested case."""
    settings.tool_defaults = {"pencil": {"radius": 5, "spacing": 2}}
    assert settings.tool_defaults == {"pencil": {"radius": 5, "spacing": 2}}


def test_no_stored_tool_defaults_is_an_empty_mapping(settings):
    assert settings.tool_defaults == {}


def test_a_corrupt_tool_defaults_entry_yields_an_empty_mapping(settings):
    settings.backend.setValue(KEY_TOOL_DEFAULTS, "{not json")
    assert settings.tool_defaults == {}


def test_tool_defaults_keep_numbers_choices_and_flags_and_discard_the_rest(settings):
    """Discarded rather than repaired: whatever survives is clamped by the
    tool itself, so the worst a hand-edited file can do is a default.

    A choice option's value is a *string* and has to survive, which this used
    to assert the opposite of. `true` survives too, and as a real `bool`: the
    store is JSON inside one string, not an ini value, so a flag round-trips
    without ever passing through 0 or 1.

    **Asserted with `is True`, not `== True`**: `1 == True` in Python, so an
    equality check alone stays green against a value narrowed to an int.
    """
    settings.backend.setValue(
        KEY_TOOL_DEFAULTS,
        '{"pencil": {"radius": 4, "smooth": true}, '
        '"wand": {"match": "global", "sticky": false}, "bogus": 7}',
    )
    stored = settings.tool_defaults
    assert stored == {
        "pencil": {"radius": 4, "smooth": True},
        "wand": {"match": "global", "sticky": False},
    }
    assert stored["pencil"]["smooth"] is True
    assert stored["wand"]["sticky"] is False


def test_a_choice_option_survives_a_round_trip(settings):
    """Both directions, because this layer used to break in both: a string was
    silently dropped on the way out and raised `int()` on the way back in."""
    settings.tool_defaults = {"wand": {"match": "global"}, "pencil": {"radius": 3}}
    assert settings.tool_defaults == {
        "wand": {"match": "global"},
        "pencil": {"radius": 3},
    }


def test_a_flag_option_survives_a_round_trip_through_a_real_file(ini):
    """A `BoolOption` default has to reach a later run still a flag.

    **Read back through a fresh `WindowSettings` over the same file** rather
    than through the object that wrote it, the same rule
    `test_document_groups_round_trip_through_a_real_file` follows.

    **And asserted with `is`, plus on the stored JSON itself.** The narrowing
    this guards against turns `True` into `1` on the way out, and `1 == True`
    in Python, so a plain equality assertion passes against the bug it is
    meant to catch. The raw read is what pins that the *file* holds `true`
    rather than `1`, which is the only difference a later run can see.
    """
    written = settings_over(ini)
    written.tool_defaults = {"brush": {"antialias": True, "wrap": False, "radius": 3}}
    assert written.flush() is True

    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.sync()
    on_disk = json.loads(raw.value(KEY_TOOL_DEFAULTS))["brush"]
    assert on_disk["antialias"] is True
    assert on_disk["wrap"] is False

    read = settings_over(ini).tool_defaults
    assert read == {"brush": {"antialias": True, "wrap": False, "radius": 3}}
    assert read["brush"]["antialias"] is True
    assert read["brush"]["wrap"] is False


def test_this_layer_stores_a_shared_option_it_is_handed(settings):
    """**The boundary, stated so it is not mistaken for a gap.**

    `combine` round-trips perfectly well here, and must still never reach the
    file under a tool's name, but "does this tool own this option" is
    `tools.defaults.prune_to_overrides`'s question, not this layer's. Pinning
    the split here is what stops someone adding an ownership check in two
    places, or removing it from the one place that has it.
    """
    settings.tool_defaults = {"select": {"combine": "union"}}
    assert settings.tool_defaults == {"select": {"combine": "union"}}


def test_a_colour_option_round_trips_as_a_list_of_four_numbers(ini):
    """Written from the tuple a tool holds, read back as the JSON list: this
    layer does not know what a colour is, and the option's `clamp` makes it a
    tuple again. Read through a fresh `WindowSettings` over the same file."""
    written = settings_over(ini)
    written.tool_defaults = {"text": {"shadow_colour": (10, 20, 30, 255), "size": 12}}
    assert written.flush() is True

    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.sync()
    assert json.loads(raw.value(KEY_TOOL_DEFAULTS)) == {
        "text": {"shadow_colour": [10, 20, 30, 255], "size": 12}
    }
    assert settings_over(ini).tool_defaults == {
        "text": {"shadow_colour": [10, 20, 30, 255], "size": 12}
    }


def test_a_list_that_is_not_four_whole_numbers_is_discarded(settings):
    settings.backend.setValue(
        KEY_TOOL_DEFAULTS,
        '{"text": {"good": [1, 2, 3, 4], "short": [1, 2, 3], "flag": [true, 2, 3, 4], '
        '"text": ["a", 2, 3, 4], "fraction": [1.5, 2, 3, 4], "nested": [[1], 2, 3, 4]}}',
    )
    assert settings.tool_defaults == {"text": {"good": [1, 2, 3, 4]}}


def test_the_default_selection_mode_defaults_to_replace(settings):
    assert settings.default_selection_mode == "replace"


def test_the_default_selection_mode_round_trips(settings):
    settings.default_selection_mode = "union"
    assert settings.default_selection_mode == "union"


def test_a_selection_mode_no_build_offers_degrades_to_replace(settings):
    """A config written by a build with a mode this one dropped, which is the
    case `ChoiceOption.clamp` falls back for rather than raising."""
    settings.backend.setValue(KEY_DEFAULT_SELECTION_MODE, "xor")
    assert settings.default_selection_mode == "replace"


def test_the_startup_tool_defaults_to_the_pencil(settings):
    assert settings.startup_tool == DEFAULT_STARTUP_TOOL


def test_the_startup_tool_round_trips(settings):
    settings.startup_tool = "wand"
    assert settings.startup_tool == "wand"


def test_a_startup_tool_no_build_offers_degrades_to_the_pencil(settings):
    """Degraded rather than honoured, because the alternative is a window that
    opens holding no tool at all: `select_tool` returns early on a name it
    cannot build, and nothing downstream says so."""
    settings.backend.setValue(KEY_STARTUP_TOOL, "no-such-tool")
    assert settings.startup_tool == DEFAULT_STARTUP_TOOL


def test_writing_an_unknown_startup_tool_stores_the_default_instead(settings):
    """The other side of the same guard: a bad name is corrected on the way in
    as well, so the file never holds one at all."""
    settings.startup_tool = "no-such-tool"
    assert settings.backend.value(KEY_STARTUP_TOOL) == DEFAULT_STARTUP_TOOL


def test_the_shift_resize_aspect_defaults_from_its_option_and_none_unstores_it(settings):
    """Read through the option's own default and `clamp`; `None` removes the
    key, which is how a writer keeps the store to the diff."""
    from daubed.tools.frame import SHIFT_ASPECT_OPTION
    from daubed.ui.settings import KEY_SHIFT_RESIZE_ASPECT

    assert settings.shift_resize_aspect == SHIFT_ASPECT_OPTION.default
    settings.shift_resize_aspect = "current"
    assert settings.shift_resize_aspect == "current"
    settings.shift_resize_aspect = None
    assert not settings.backend.contains(KEY_SHIFT_RESIZE_ASPECT)
    settings.backend.setValue(KEY_SHIFT_RESIZE_ASPECT, "sideways")
    assert settings.shift_resize_aspect == SHIFT_ASPECT_OPTION.default


# ----------------------------------------------------------------------
# The selection wash colour
# ----------------------------------------------------------------------


def test_the_selection_shade_colour_defaults_to_the_canvas_default(settings):
    assert settings.selection_shade_colour == DEFAULT_SELECTION_SHADE_COLOUR


def test_the_selection_shade_colour_round_trips(settings):
    settings.selection_shade_colour = "#3388ff"
    assert settings.selection_shade_colour == "#3388ff"


def test_an_empty_selection_shade_colour_means_no_wash(settings):
    """One key, not a colour plus a boolean. Two keys that can disagree about
    whether shading is on is one more state than the feature has."""
    settings.selection_shade_colour = ""
    assert settings.selection_shade_colour == ""


def test_a_non_string_shade_colour_degrades_to_the_default(settings):
    """Nothing in this module raises on a broken config: losing a preference
    is an annoyance and refusing to start is not."""
    settings.backend.setValue(KEY_SELECTION_SHADE_COLOUR, 17)
    assert settings.selection_shade_colour == DEFAULT_SELECTION_SHADE_COLOUR


# ----------------------------------------------------------------------
# The default primary/secondary colour pair
# ----------------------------------------------------------------------


def test_the_default_colours_default_to_black_and_white(settings):
    assert settings.default_primary_colour == DEFAULT_DEFAULT_PRIMARY_COLOUR
    assert settings.default_secondary_colour == DEFAULT_DEFAULT_SECONDARY_COLOUR


def test_the_default_colours_round_trip(settings):
    settings.default_primary_colour = "#ff8800"
    settings.default_secondary_colour = "#112233"
    assert settings.default_primary_colour == "#ff8800"
    assert settings.default_secondary_colour == "#112233"


def test_an_empty_default_colour_falls_back_to_black_or_white(settings):
    """Unlike the wash colour, an empty string is not a meaningful state
    here: there is no "no default" to fall back to, only black or white."""
    settings.default_primary_colour = ""
    settings.default_secondary_colour = ""
    assert settings.default_primary_colour == DEFAULT_DEFAULT_PRIMARY_COLOUR
    assert settings.default_secondary_colour == DEFAULT_DEFAULT_SECONDARY_COLOUR


def test_a_non_string_default_colour_degrades_to_the_default(settings):
    settings.backend.setValue(KEY_DEFAULT_PRIMARY_COLOUR, 17)
    settings.backend.setValue(KEY_DEFAULT_SECONDARY_COLOUR, 17)
    assert settings.default_primary_colour == DEFAULT_DEFAULT_PRIMARY_COLOUR
    assert settings.default_secondary_colour == DEFAULT_DEFAULT_SECONDARY_COLOUR


def test_confirm_discard_reads_false_back_from_the_ini_string_form(ini):
    """A stored `False` reaches a later run as the string "false", which is
    truthy, so a direct `value()` read would make this the one toggle nobody
    could turn off, on a guard against losing work.

    **The string is written here deliberately, because a same-process
    round-trip cannot catch this.** QSettings caches by file path across
    instances in one process, so writing `False` and reading it back returns
    the cached bool and the string form is never exercised. Only a fresh
    process sees what is actually on disk, which is `confirm_discard=false`.
    """
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_CONFIRM_DISCARD, "false")
    raw.sync()

    assert settings_over(ini).confirm_discard is False


def test_show_brush_outline_reads_false_back_from_the_ini_string_form(ini):
    """The same trap as `confirm_discard`, written as the raw string for the
    same reason: a same-process round-trip only ever sees the cached bool."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_SHOW_BRUSH_OUTLINE, "false")
    raw.sync()

    assert settings_over(ini).show_brush_outline is False


def test_show_tool_icon_cursor_reads_false_back_from_the_ini_string_form(ini):
    """`show_brush_outline`'s trap again: only a raw string write reaches the
    read path a later process sees."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_SHOW_TOOL_ICON_CURSOR, "false")
    raw.sync()

    assert settings_over(ini).show_tool_icon_cursor is False


def test_show_rulers_reads_false_back_from_the_ini_string_form(ini):
    """`show_brush_outline`'s trap with the default the other way round: a
    plain `bool()` of the stored "false" would turn the rulers on."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_SHOW_RULERS, "false")
    raw.sync()

    assert settings_over(ini).show_rulers is False


def test_ruler_steps_degrade_on_read_and_refuse_on_write(settings):
    from daubed.render.ruler_ticks import RULER_STEP_MODES
    from daubed.ui.settings import DEFAULT_RULER_STEPS, KEY_RULER_STEPS

    assert DEFAULT_RULER_STEPS == "decimal" == RULER_STEP_MODES[0]
    settings.ruler_steps = "binary"
    assert settings.ruler_steps == "binary"
    settings.ruler_steps = "decimal"
    assert settings.ruler_steps == "decimal"
    settings.backend.setValue(KEY_RULER_STEPS, "hexadecimal")
    assert settings.ruler_steps == DEFAULT_RULER_STEPS
    settings.backend.setValue(KEY_RULER_STEPS, 17)
    assert settings.ruler_steps == DEFAULT_RULER_STEPS
    with pytest.raises(ValueError, match="unknown ruler steps"):
        settings.ruler_steps = "hexadecimal"


def test_the_pixel_aspect_is_stored_as_a_diff_and_degrades_on_read(settings):
    from fractions import Fraction

    from daubed.render.viewport import PIXEL_ASPECT_TALL
    from daubed.ui.settings import DEFAULT_PIXEL_ASPECT, KEY_PIXEL_ASPECT

    assert DEFAULT_PIXEL_ASPECT == "6/5"
    assert settings.pixel_aspect == "6/5"
    assert settings.pixel_aspect_fraction == PIXEL_ASPECT_TALL
    settings.pixel_aspect = "3/5"
    assert settings.backend.value(KEY_PIXEL_ASPECT) == "3/5"
    assert settings.pixel_aspect_fraction == Fraction(3, 5)
    # Back at the default, the key goes, so a later default reaches this user.
    settings.pixel_aspect = "6/5"
    assert not settings.backend.contains(KEY_PIXEL_ASPECT)
    assert settings.pixel_aspect == "6/5"
    # Hand-edited text that parses reads back canonical, as the setter writes it.
    settings.backend.setValue(KEY_PIXEL_ASPECT, "10/6")
    assert settings.pixel_aspect == "5/3"
    for stored in ("9/2", "1", "junk", "6/0", 17):
        settings.backend.setValue(KEY_PIXEL_ASPECT, stored)
        assert settings.pixel_aspect == DEFAULT_PIXEL_ASPECT, stored
        assert settings.pixel_aspect_fraction == PIXEL_ASPECT_TALL
    for refused in ("9/2", "1", "junk", "6/0"):
        with pytest.raises(ValueError, match="pixel aspect"):
            settings.pixel_aspect = refused


def test_an_unreadable_colour_readout_mode_degrades_to_the_default(settings):
    """A hand-edited or corrupted ini must not stop the window building: the
    mode is read while the status bar is under construction."""
    settings.backend.setValue(KEY_COLOUR_READOUT_MODE, "hsl")
    assert settings.colour_readout_mode == DEFAULT_COLOUR_READOUT_MODE
    settings.backend.setValue(KEY_COLOUR_READOUT_MODE, 17)
    assert settings.colour_readout_mode == DEFAULT_COLOUR_READOUT_MODE


def test_writing_an_unknown_colour_readout_mode_is_refused(settings):
    """Reading degrades, writing refuses. The two are deliberately different:
    a bad value already on disk is not the caller's fault, but a bad value
    arriving through the setter is a bug worth surfacing where it happens."""
    with pytest.raises(ValueError, match="unknown colour readout mode"):
        settings.colour_readout_mode = "hsl"


def test_levels_gamma_numbering_round_trips_and_degrades(ini):
    from daubed.ui.settings import KEY_LEVELS_GAMMA_NUMBERING, LEVELS_GAMMA_NUMBERINGS

    assert settings_over(ini).levels_gamma_numbering == "paintnet"
    for mode in LEVELS_GAMMA_NUMBERINGS:
        written = settings_over(ini)
        written.levels_gamma_numbering = mode
        written.flush()
        assert settings_over(ini).levels_gamma_numbering == mode
    written = settings_over(ini)
    written.backend.setValue(KEY_LEVELS_GAMMA_NUMBERING, "gimp")
    assert written.levels_gamma_numbering == "paintnet"
    with pytest.raises(ValueError, match="unknown Levels gamma numbering"):
        written.levels_gamma_numbering = "gimp"


def test_zoom_interpolation_round_trips_every_mode(ini):
    for mode in ZOOM_INTERPOLATION_MODES:
        written = settings_over(ini)
        written.zoom_interpolation = mode
        written.flush()
        assert settings_over(ini).zoom_interpolation == mode


def test_an_unreadable_zoom_interpolation_degrades_to_the_default(settings):
    """A hand-edited or corrupted ini must not stop the canvas painting."""
    settings.backend.setValue(KEY_ZOOM_INTERPOLATION, "bilinear")
    assert settings.zoom_interpolation == DEFAULT_ZOOM_INTERPOLATION
    settings.backend.setValue(KEY_ZOOM_INTERPOLATION, 17)
    assert settings.zoom_interpolation == DEFAULT_ZOOM_INTERPOLATION


def test_writing_an_unknown_zoom_interpolation_mode_is_refused(settings):
    """Reading degrades, writing refuses. Same split as `colour_readout_mode`,
    for the same reason."""
    with pytest.raises(ValueError, match="unknown zoom interpolation mode"):
        settings.zoom_interpolation = "bilinear"


def test_open_zoom_mode_round_trips_every_mode(ini):
    for mode in OPEN_ZOOM_MODES:
        written = settings_over(ini)
        written.open_zoom_mode = mode
        written.flush()
        assert settings_over(ini).open_zoom_mode == mode


def test_an_unreadable_open_zoom_mode_degrades_to_the_default(settings):
    settings.backend.setValue(KEY_OPEN_ZOOM_MODE, "widest")
    assert settings.open_zoom_mode == DEFAULT_OPEN_ZOOM_MODE
    settings.backend.setValue(KEY_OPEN_ZOOM_MODE, 17)
    assert settings.open_zoom_mode == DEFAULT_OPEN_ZOOM_MODE


def test_writing_an_unknown_open_zoom_mode_is_refused(settings):
    with pytest.raises(ValueError, match="unknown open zoom mode"):
        settings.open_zoom_mode = "widest"


def test_the_tagged_profile_mode_round_trips_every_mode(ini):
    for mode in OPEN_TAGGED_PROFILE_MODES:
        written = settings_over(ini)
        written.open_tagged_profile = mode
        written.flush()
        assert settings_over(ini).open_tagged_profile == mode


def test_an_unreadable_tagged_profile_mode_degrades_to_keep(settings):
    settings.backend.setValue(KEY_OPEN_TAGGED_PROFILE, "ask")
    assert settings.open_tagged_profile == "keep"
    settings.backend.setValue(KEY_OPEN_TAGGED_PROFILE, 1)
    assert settings.open_tagged_profile == "keep"


def test_writing_an_unknown_tagged_profile_mode_is_refused(settings):
    with pytest.raises(ValueError, match="unknown tagged profile mode"):
        settings.open_tagged_profile = "ask"


# ----------------------------------------------------------------------
# Wheel bindings
# ----------------------------------------------------------------------

WHEEL_KEYS = {
    "plain": KEY_WHEEL_PLAIN,
    "ctrl": KEY_WHEEL_CTRL,
    "shift": KEY_WHEEL_SHIFT,
    "alt": KEY_WHEEL_ALT,
}


@pytest.mark.parametrize("slot", sorted(WHEEL_KEYS))
def test_a_wheel_slot_defaults_to_its_shipped_action(settings, slot):
    assert settings.wheel_bindings[slot] == DEFAULT_WHEEL_BINDINGS[slot]


@pytest.mark.parametrize("slot", sorted(WHEEL_KEYS))
def test_a_wheel_slot_round_trips_every_action(ini, slot):
    for action in WHEEL_ACTIONS:
        written = settings_over(ini)
        written.set_wheel_binding(slot, action)
        written.flush()
        assert settings_over(ini).wheel_bindings[slot] == action


@pytest.mark.parametrize("slot", sorted(WHEEL_KEYS))
def test_an_unknown_wheel_action_is_rejected_on_write_and_ignored_on_read(
    settings, slot
):
    with pytest.raises(ValueError, match="unknown wheel action"):
        settings.set_wheel_binding(slot, "pan")
    settings.backend.setValue(WHEEL_KEYS[slot], "pan")
    assert settings.wheel_bindings[slot] == DEFAULT_WHEEL_BINDINGS[slot]
    settings.backend.setValue(WHEEL_KEYS[slot], 17)
    assert settings.wheel_bindings[slot] == DEFAULT_WHEEL_BINDINGS[slot]


def test_an_unknown_wheel_slot_is_refused(settings):
    with pytest.raises(ValueError, match="unknown wheel slot"):
        settings.set_wheel_binding("meta", "zoom")
    with pytest.raises(ValueError, match="unknown wheel slot"):
        settings.clear_wheel_binding("meta")


def test_one_unreadable_wheel_slot_leaves_the_others_alone(settings):
    settings.set_wheel_binding("ctrl", "scroll-vertical")
    settings.set_wheel_binding("shift", "zoom")
    settings.set_wheel_binding("alt", "scroll-horizontal")
    settings.backend.setValue(KEY_WHEEL_PLAIN, "banana")
    assert settings.wheel_bindings == {
        "plain": DEFAULT_WHEEL_BINDINGS["plain"],
        "ctrl": "scroll-vertical",
        "shift": "zoom",
        "alt": "scroll-horizontal",
    }


def test_clearing_a_wheel_slot_removes_its_key_from_the_file(ini):
    """Only overrides are stored, so clearing must remove the key rather than
    write the default. Read through a view opened after the write, since a
    `QSettings` answers from its own in-process cache."""
    written = settings_over(ini)
    written.set_wheel_binding("plain", "zoom")
    written.flush()
    assert QSettings(str(ini), QSettings.IniFormat).contains(KEY_WHEEL_PLAIN)
    written.clear_wheel_binding("plain")
    written.flush()
    assert not QSettings(str(ini), QSettings.IniFormat).contains(KEY_WHEEL_PLAIN)
    assert settings_over(ini).wheel_bindings["plain"] == "scroll-vertical"


def test_wheel_actions_agrees_with_the_canvas():
    """Duplicated deliberately (this module stays free of the canvas widget)
    and guarded here so the two cannot silently drift apart."""
    from PyQt5.QtCore import Qt

    from daubed.ui import canvas_widget

    assert set(WHEEL_ACTIONS) == {
        canvas_widget.SCROLL_VERTICAL,
        canvas_widget.ZOOM,
        canvas_widget.SCROLL_HORIZONTAL,
        canvas_widget.TOOL_SIZE,
    }
    assert DEFAULT_WHEEL_BINDINGS == {
        "plain": canvas_widget.wheel_action(Qt.NoModifier),
        "ctrl": canvas_widget.wheel_action(Qt.ControlModifier),
        "shift": canvas_widget.wheel_action(Qt.ShiftModifier),
        "alt": canvas_widget.wheel_action(Qt.AltModifier),
    }


# ----------------------------------------------------------------------
# Document groups
# ----------------------------------------------------------------------


def test_no_stored_document_groups_is_an_empty_list(settings):
    assert settings.document_groups == []


def test_document_groups_round_trip_through_a_real_file(ini):
    """**Written as a string and read back through a fresh `WindowSettings`
    over the same file**, never verified through the same in-process object:
    QSettings caches by file path within one process
    (`test_confirm_discard_reads_false_back_from_the_ini_string_form` records
    the same trap), so a same-process round trip could pass while a later
    run reading the actual stored bytes would not.
    """
    written = settings_over(ini)
    written.document_groups = [
        {"name": "Imps", "paths": ["a.png", "b.png"], "collapsed": True},
        {"name": "Zombies", "paths": [], "collapsed": False},
    ]
    assert written.flush() is True

    read = settings_over(ini)
    assert read.document_groups == [
        {"name": "Imps", "paths": ["a.png", "b.png"], "collapsed": True},
        {"name": "Zombies", "paths": [], "collapsed": False},
    ]


def test_a_bare_string_document_groups_blob_yields_no_groups(ini):
    """**Positive control, case 1: not even a list.** A hand-edited ini can
    put a bare JSON string where a list belongs; that has to degrade to `[]`
    rather than raise or be iterated character by character.
    """
    written = settings_over(ini)
    written.backend.setValue(KEY_DOCUMENT_GROUPS, '"just a string"')
    assert written.flush() is True
    assert settings_over(ini).document_groups == []


def test_a_list_of_ints_document_groups_blob_yields_no_groups(ini):
    """**Positive control, case 2: a list, but not of dicts.**"""
    written = settings_over(ini)
    written.backend.setValue(KEY_DOCUMENT_GROUPS, "[1, 2, 3]")
    assert written.flush() is True
    assert settings_over(ini).document_groups == []


def test_a_dict_with_a_dict_where_paths_belongs_yields_no_groups(ini):
    """**Positive control, case 3: valid JSON, wrong shape**, not merely
    invalid JSON. This is the case a bare `try/except ValueError` around
    `json.loads` cannot catch on its own: the string parses fine, and the
    structural type checks are what have to reject it.

    Verified red-then-green: with the `isinstance(paths, list)` (and the
    `all(isinstance(p, str) ...)`) check removed from the getter, this entry
    survives and comes back with `paths` still holding the bare dict, which
    is not a shape `DocumentGroups.from_json_ready` could consume without
    raising the first time it tried to resolve a path from it.
    """
    written = settings_over(ini)
    written.backend.setValue(
        KEY_DOCUMENT_GROUPS, '[{"name": "a", "paths": {"x": 1}, "collapsed": false}]'
    )
    assert written.flush() is True
    assert settings_over(ini).document_groups == []


def test_a_corrupt_document_groups_entry_yields_an_empty_list(ini):
    written = settings_over(ini)
    written.backend.setValue(KEY_DOCUMENT_GROUPS, "{not json")
    assert written.flush() is True
    assert settings_over(ini).document_groups == []


def test_a_document_groups_entry_missing_a_field_is_dropped(ini):
    """One malformed entry among good ones is dropped alone, matching
    `test_a_malformed_confirmed_addon_entry_is_dropped_rather_than_repaired`'s
    shape: the cost of dropping one bad entry is losing one grouping, and the
    cost of keeping it is a group `DocumentGroups.from_json_ready` cannot
    build."""
    written = settings_over(ini)
    written.backend.setValue(
        KEY_DOCUMENT_GROUPS,
        '[{"name": "Imps", "paths": ["a.png"], "collapsed": false}, '
        '{"name": "Broken", "paths": ["b.png"]}]',
    )
    assert written.flush() is True
    assert settings_over(ini).document_groups == [
        {"name": "Imps", "paths": ["a.png"], "collapsed": False}
    ]


def test_no_stored_favourite_colours_is_an_empty_list(settings):
    assert settings.favourite_colours == []


def test_favourite_colours_round_trip_through_a_real_file(ini):
    """Read back through a fresh `WindowSettings` **and** a raw QSettings, the
    `document_groups` rule. The raw read pins that the file holds the JSON
    string: a setter handing QSettings the list itself passes a same-process
    read through the cache, and the ini backend returns a one-entry list as a
    bare string to a later run.

    Verified red-then-green: with the setter storing `list(colours)` instead
    of its JSON dump, the raw assertion fails.
    """
    colours = FavouriteColours(((255, 0, 0, 255), (0, 128, 255, 64)))
    written = settings_over(ini)
    written.favourite_colours = colours.to_json_ready()
    assert written.flush() is True

    raw = QSettings(str(ini), QSettings.IniFormat).value(KEY_FAVOURITE_COLOURS)
    assert raw == '["#ff0000ff", "#0080ff40"]'
    read = settings_over(ini).favourite_colours
    assert read == ["#ff0000ff", "#0080ff40"]
    assert FavouriteColours.from_json_ready(read) == colours


def test_favourite_colours_read_back_from_the_ini_string_form(ini):
    """The form a later process sees, written raw because a same-process
    round trip only ever returns the cached value."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_FAVOURITE_COLOURS, '["#ff0000ff"]')
    raw.sync()

    assert settings_over(ini).favourite_colours == ["#ff0000ff"]


def test_a_corrupt_favourite_colours_blob_yields_an_empty_list(ini):
    """Verified red-then-green: without the `try/except ValueError` around
    `json.loads`, this raises `JSONDecodeError` instead."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_FAVOURITE_COLOURS, "{not json")
    raw.sync()

    assert settings_over(ini).favourite_colours == []


@pytest.mark.parametrize("stored", ['"#ff0000ff"', '{"a": "#ff0000ff"}', "7"])
def test_a_favourite_colours_blob_that_is_not_a_list_yields_an_empty_list(
    ini, stored
):
    """Valid JSON, wrong shape: a bare `try/except` cannot catch this, so the
    `isinstance(stored, list)` check has to. Verified red-then-green: without
    it, each blob comes back as the decoded string, dict or int."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_FAVOURITE_COLOURS, stored)
    raw.sync()

    assert settings_over(ini).favourite_colours == []


def test_bad_favourite_entries_pass_through_for_the_model_to_drop(ini):
    """The property hands a list over whole; the model keeps the good entry
    alone, so one bad entry never costs the rest of the strip."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_FAVOURITE_COLOURS, '["#ff0000ff", 7, "red", "#ff0000ff"]')
    raw.sync()

    stored = settings_over(ini).favourite_colours
    assert stored == ["#ff0000ff", 7, "red", "#ff0000ff"]
    assert FavouriteColours.from_json_ready(stored) == FavouriteColours(
        ((255, 0, 0, 255),)
    )


@pytest.mark.parametrize(
    ("stored", "present"),
    [(None, False), ("[]", True), ("{not json", True), ('["#ff0000ff", 7]', True)],
)
def test_favourite_colours_presence_tells_a_first_run_from_a_stored_empty(
    ini, stored, present
):
    """`favourite_colours` reads `[]` for an absent key, an explicit empty
    list and a corrupt blob alike; only presence tells a first run apart.
    Reading it writes nothing."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    if stored is not None:
        raw.setValue(KEY_FAVOURITE_COLOURS, stored)
    raw.sync()

    settings = settings_over(ini)
    assert settings.has_favourite_colours is present
    settings.flush()
    assert QSettings(str(ini), QSettings.IniFormat).contains(KEY_FAVOURITE_COLOURS) is present


def test_favourite_rows_round_trip_through_a_real_file_at_both_ends(ini):
    for rows in (1, 8, 5):
        written = settings_over(ini)
        written.favourite_rows = rows
        assert written.flush() is True
        assert settings_over(ini).favourite_rows == rows
    assert "favourite_rows=5" in ini.read_text()


def test_the_favourite_rows_setter_clamps_to_one_through_eight(ini):
    settings = settings_over(ini)
    settings.favourite_rows = 0
    assert settings.favourite_rows == 1
    settings.favourite_rows = 99
    assert settings.favourite_rows == 8


@pytest.mark.parametrize(
    "stored", ["nonsense", "", "2.5", 0, 9, -1, 2.5, True, False, " 4 "]
)
def test_an_invalid_stored_favourite_row_count_is_the_default(ini, stored):
    """A bool or a fraction must not slip through as `int(True)` or
    `int(2.5)`. The last case is a valid ini spelling and reads as 4."""
    written = settings_over(ini)
    written.backend.setValue(KEY_FAVOURITE_ROWS, stored)
    # The same-process value keeps its Python type, which is the case a
    # non-ini backend would hand back.
    expected = 4 if stored == " 4 " else DEFAULT_FAVOURITE_ROWS
    assert written.favourite_rows == expected
    written.flush()
    assert settings_over(ini).favourite_rows == expected


def test_favourite_columns_round_trip_through_a_real_file_at_both_ends(ini):
    """0 is Auto, a real value rather than an absent one."""
    for columns in (0, 32, 12):
        written = settings_over(ini)
        written.favourite_columns = columns
        assert written.flush() is True
        assert settings_over(ini).favourite_columns == columns
    assert "favourite_columns=12" in ini.read_text()


def test_the_favourite_columns_setter_clamps_to_auto_through_thirty_two(ini):
    settings = settings_over(ini)
    settings.favourite_columns = -3
    assert settings.favourite_columns == 0
    settings.favourite_columns = 99
    assert settings.favourite_columns == 32


@pytest.mark.parametrize(
    "stored", ["nonsense", "", "2.5", -1, 33, 2.5, True, False, " 4 "]
)
def test_an_invalid_stored_favourite_column_count_is_the_default(ini, stored):
    written = settings_over(ini)
    written.backend.setValue(KEY_FAVOURITE_COLUMNS, stored)
    expected = 4 if stored == " 4 " else DEFAULT_FAVOURITE_COLUMNS
    assert written.favourite_columns == expected
    written.flush()
    assert settings_over(ini).favourite_columns == expected


def test_the_doom_picture_transparent_index_defaults_to_the_codecs_own(settings):
    from daubed.io.doom_codec import DEFAULT_TRANSPARENT_INDEX

    assert DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX == DEFAULT_TRANSPARENT_INDEX == 247
    assert settings.doom_picture_transparent_index == 247


def test_the_doom_picture_transparent_index_round_trips_through_the_file(ini):
    written = settings_over(ini)
    written.doom_picture_transparent_index = 5
    written.flush()

    assert settings_over(ini).doom_picture_transparent_index == 5


@pytest.mark.parametrize("stored", ["abc", "-1", "256", "", "3.5"])
def test_a_nonsense_doom_picture_transparent_index_falls_back_to_247(ini, stored):
    """The ini backend hands every value back as a string, and a corrupted or
    hand-edited file must degrade, never make Open raise."""
    written = settings_over(ini)
    written.backend.setValue(KEY_DOOM_PICTURE_TRANSPARENT_INDEX, stored)
    written.flush()

    assert settings_over(ini).doom_picture_transparent_index == 247


# ----------------------------------------------------------------------
# Onion skin
# ----------------------------------------------------------------------


def test_the_onion_settings_default_to_the_decided_values(settings):
    """One frame each side at 35%, tinted, not wrapped: the canvas's own
    `OnionSkin` defaults, so a window with no store looks the same."""
    from daubed.render.frame_view import OnionSkin

    assert settings.onion_before == 1
    assert settings.onion_after == 1
    assert settings.onion_opacity == 35
    assert settings.onion_tint is True
    assert settings.onion_wrap is False
    onion = OnionSkin()
    assert (onion.before, onion.after, onion.opacity, onion.tint, onion.wrap) == (
        1, 1, 0.35, True, False,
    )


def test_the_onion_settings_round_trip_through_the_file(ini):
    written = settings_over(ini)
    written.onion_before = 0
    written.onion_after = 5
    written.onion_opacity = 90
    written.onion_tint = False
    written.onion_wrap = True
    written.flush()

    read = settings_over(ini)
    assert (read.onion_before, read.onion_after, read.onion_opacity) == (0, 5, 90)
    assert read.onion_tint is False
    assert read.onion_wrap is True


@pytest.mark.parametrize(
    "key, stored, name, default",
    [
        (KEY_ONION_BEFORE, "nonsense", "onion_before", 1),
        (KEY_ONION_BEFORE, 6, "onion_before", 1),
        (KEY_ONION_BEFORE, -1, "onion_before", 1),
        (KEY_ONION_AFTER, "2.5", "onion_after", 1),
        (KEY_ONION_AFTER, 9, "onion_after", 1),
        (KEY_ONION_OPACITY, 4, "onion_opacity", 35),
        (KEY_ONION_OPACITY, 91, "onion_opacity", 35),
        (KEY_ONION_OPACITY, "half", "onion_opacity", 35),
    ],
)
def test_an_invalid_stored_onion_setting_falls_back_to_its_default(
    ini, key, stored, name, default
):
    written = settings_over(ini)
    written.backend.setValue(key, stored)
    written.flush()
    assert getattr(settings_over(ini), name) == default


@pytest.mark.parametrize(
    "key, name", [(KEY_ONION_TINT, "onion_tint"), (KEY_ONION_WRAP, "onion_wrap")]
)
@pytest.mark.parametrize("stored, expected", [("false", False), ("true", True)])
def test_the_onion_flags_read_the_ini_string_form(ini, key, name, stored, expected):
    """Written as the raw string, for `show_brush_outline`'s reason: a
    same-process round-trip only ever sees the cached bool."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(key, stored)
    raw.sync()

    assert getattr(settings_over(ini), name) is expected


def test_the_onion_setters_clamp(settings):
    settings.onion_before = 9
    settings.onion_after = -2
    settings.onion_opacity = 100
    assert (settings.onion_before, settings.onion_after) == (5, 0)
    assert settings.onion_opacity == 90
    settings.onion_opacity = 1
    assert settings.onion_opacity == 5


# ----------------------------------------------------------------------
# The Palette Preview dock's values
# ----------------------------------------------------------------------


def test_palette_preview_defaults_before_anything_is_stored(settings):
    from daubed.ui.settings import default_palette_preview

    assert settings.palette_preview == default_palette_preview()


def test_palette_preview_round_trips_through_the_ini_file(ini, tmp_path):
    source = tmp_path / "maps.wad"
    source.write_bytes(b"PWAD")
    values = {
        "source": str(source),
        "table": "FOGMAP",
        "row": 12,
        "fade": [10, 200, 30],
        "speed": 20,
        "first": 32,
        "last": 47,
    }
    settings_over(ini).palette_preview = values
    assert settings_over(ini).palette_preview == values


def test_a_vanished_colormap_source_is_dropped_on_read(ini, tmp_path):
    from daubed.ui.settings import default_palette_preview

    settings_over(ini).palette_preview = {
        "source": str(tmp_path / "gone.wad"),
        "table": "COLORMAP",
        "row": 3,
    }
    read = settings_over(ini).palette_preview
    assert read["source"] is None and read["table"] is None
    assert read["row"] == 3
    assert read["fade"] == default_palette_preview()["fade"]


@pytest.mark.parametrize(
    "stored",
    [
        {"row": -1, "speed": 0, "first": 300, "last": "x", "fade": [1, 2]},
        {"speed": True, "fade": [0, 0, 256]},
        ["not", "a", "dict"],
    ],
)
def test_damaged_palette_preview_values_degrade_to_defaults(ini, stored):
    import json

    from daubed.ui.settings import KEY_PALETTE_PREVIEW, default_palette_preview

    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_PALETTE_PREVIEW, json.dumps(stored))
    raw.sync()
    assert settings_over(ini).palette_preview == default_palette_preview()


def test_damaged_palette_preview_json_degrades_to_defaults(ini):
    from daubed.ui.settings import KEY_PALETTE_PREVIEW, default_palette_preview

    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_PALETTE_PREVIEW, "{not json")
    raw.sync()
    assert settings_over(ini).palette_preview == default_palette_preview()


def test_sprite_check_switches_round_trip_and_an_empty_map_removes_the_key(ini):
    """Pruning is the writer's; this layer stores what it is given, unknown ids
    included, and an empty diff leaves no key behind."""
    settings_over(ini).sprite_check_rules = {"orphans": False, "doom_rule": True}
    assert settings_over(ini).sprite_check_rules == {"orphans": False, "doom_rule": True}
    settings_over(ini).sprite_check_rules = {}
    assert QSettings(str(ini), QSettings.IniFormat).value(KEY_SPRITE_CHECK_RULES) is None
    assert settings_over(ini).sprite_check_rules == {}


@pytest.mark.parametrize("stored", ["{not json", '["orphans"]', '{"orphans": "no"}', '{"a": 1}'])
def test_damaged_sprite_check_switches_read_as_empty(ini, stored):
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_SPRITE_CHECK_RULES, stored)
    raw.sync()
    assert settings_over(ini).sprite_check_rules == {}


# ----------------------------------------------------------------------
# The sprite sheet dialog's last grid
# ----------------------------------------------------------------------


def _slicer_keys(ini) -> list[str]:
    """Read through a fresh view: a `QSettings` answers from its own cache."""
    fresh = QSettings(str(ini), QSettings.IniFormat)
    return sorted(key for key in fresh.allKeys() if key.startswith("slicer/"))


def test_slicer_grid_defaults_before_anything_is_stored(settings):
    assert settings.slicer_grid == SlicerGrid()
    assert settings.slicer_grid.cell is None


def test_slicer_grid_round_trips_through_the_ini_file(ini):
    grid = SlicerGrid(
        mode=SlicerMode.COUNT, cell=(16, 24), count=(4, 2), margin=(1, 2),
        spacing=(3, 4), skip_empty=False, merge=0, align="top_left",
    )
    written = settings_over(ini)
    written.slicer_grid = grid
    assert written.flush() is True

    assert settings_over(ini).slicer_grid == grid


def test_a_default_slicer_grid_writes_no_key(ini):
    written = settings_over(ini)
    written.slicer_grid = SlicerGrid()
    written.flush()

    assert _slicer_keys(ini) == []


def test_a_slicer_field_back_at_its_default_removes_its_keys(ini):
    written = settings_over(ini)
    written.slicer_grid = SlicerGrid(
        mode=SlicerMode.DETECT, cell=(8, 8), count=(3, 3), margin=(1, 1),
        spacing=(2, 2), skip_empty=False, merge=5, align="centre",
    )
    written.flush()
    assert len(_slicer_keys(ini)) == 12

    written.slicer_grid = SlicerGrid(margin=(1, 1))
    written.flush()

    assert _slicer_keys(ini) == [KEY_SLICER_MARGIN_X, KEY_SLICER_MARGIN_Y]
    assert settings_over(ini).slicer_grid == SlicerGrid(margin=(1, 1))


@pytest.mark.parametrize("stored, expected", [("false", False), ("true", True)])
def test_slicer_skip_empty_reads_the_ini_string_form(ini, stored, expected):
    """Written as the raw string, for `show_brush_outline`'s reason: a
    same-process round-trip only ever sees the cached bool."""
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_SLICER_SKIP_EMPTY, stored)
    raw.sync()

    assert settings_over(ini).slicer_grid.skip_empty is expected


@pytest.mark.parametrize(
    "stored, field",
    [
        ({KEY_SLICER_MODE: "sideways"}, "mode"),
        ({KEY_SLICER_MODE: "size"}, "mode"),
        ({KEY_SLICER_MERGE: "near"}, "merge"),
        ({KEY_SLICER_MERGE: 65}, "merge"),
        ({KEY_SLICER_MERGE: -1}, "merge"),
        ({KEY_SLICER_ALIGN: "left"}, "align"),
        ({KEY_SLICER_CELL_WIDTH: "wide", KEY_SLICER_CELL_HEIGHT: 8}, "cell"),
        ({KEY_SLICER_CELL_WIDTH: 8}, "cell"),
        ({KEY_SLICER_CELL_WIDTH: 0, KEY_SLICER_CELL_HEIGHT: 8}, "cell"),
        ({KEY_SLICER_CELL_WIDTH: 8, KEY_SLICER_CELL_HEIGHT: 10001}, "cell"),
        ({KEY_SLICER_COLUMNS: "2.5", KEY_SLICER_ROWS: 2}, "count"),
        ({KEY_SLICER_COLUMNS: 0, KEY_SLICER_ROWS: 2}, "count"),
        ({KEY_SLICER_MARGIN_X: -1, KEY_SLICER_MARGIN_Y: 2}, "margin"),
        ({KEY_SLICER_SPACING_X: 2, KEY_SLICER_SPACING_Y: "x"}, "spacing"),
        ({KEY_SLICER_SKIP_EMPTY: "banana"}, "skip_empty"),
    ],
)
def test_a_damaged_slicer_field_degrades_alone(ini, stored, field):
    """The damaged field reads as its default while an intact neighbour,
    stored beside it, survives."""
    intact = {
        "mode": (KEY_SLICER_MODE, "detect", SlicerMode.DETECT),
        "margin": ((KEY_SLICER_MARGIN_X, KEY_SLICER_MARGIN_Y), (5, 6), (5, 6)),
    }
    neighbour = "margin" if field != "margin" else "mode"
    raw = QSettings(str(ini), QSettings.IniFormat)
    for key, value in stored.items():
        raw.setValue(key, value)
    keys, value, expected = intact[neighbour]
    if isinstance(keys, tuple):
        for key, part in zip(keys, value):
            raw.setValue(key, part)
    else:
        raw.setValue(keys, value)
    raw.sync()

    read = settings_over(ini).slicer_grid
    assert getattr(read, field) == getattr(SlicerGrid(), field)
    assert getattr(read, neighbour) == expected


# ----------------------------------------------------------------------
# The Tiling Settings dialog's intervals and shift
# ----------------------------------------------------------------------


def _store_raw_lattice(ini, text: str) -> None:
    raw = QSettings(str(ini), QSettings.IniFormat)
    raw.setValue(KEY_TILING_LATTICE, text)
    raw.sync()


def test_the_tiling_lattice_defaults_before_anything_is_stored(settings):
    assert settings.backend.contains(KEY_TILING_LATTICE) is False
    assert settings.tiling_lattice == TilingLattice()


@pytest.mark.parametrize("across", [0, -3, "x", True, 100000])
def test_a_damaged_tiling_interval_degrades_alone(ini, across):
    """Read back through a real ini: the bad interval is the image's size
    again while a valid one beside it survives."""
    _store_raw_lattice(ini, json.dumps({"across": across, "down": 16}))

    assert settings_over(ini).tiling_lattice == TilingLattice(None, 16, 0)


@pytest.mark.parametrize("bad", [0, -3, "x", True, 100000, None])
def test_a_damaged_tiling_count_degrades_alone(ini, bad):
    """A bad count is unlimited again; the other count and the interval
    beside it survive."""
    _store_raw_lattice(ini, json.dumps({"across": 8, "count_across": bad, "count_down": 2}))

    assert settings_over(ini).tiling_lattice == TilingLattice(8, count_down=2)


# Control: the reader defaulting a missing count to 1 turns tiling off on
# that axis for anyone upgrading: red.
def test_a_tiling_lattice_from_before_the_counts_reads_them_as_unlimited(ini):
    _store_raw_lattice(ini, json.dumps({"across": 16, "down": 24, "shift": 8}))

    assert settings_over(ini).tiling_lattice == TilingLattice(16, 24, 8, None, None)


def test_a_tiling_lattice_writes_a_count_only_when_set(ini):
    written = settings_over(ini)
    written.tiling_lattice = TilingLattice(count_down=5)
    written.flush()

    fresh = QSettings(str(ini), QSettings.IniFormat)
    assert json.loads(fresh.value(KEY_TILING_LATTICE)) == {"count_down": 5}


def test_a_negative_tiling_shift_degrades_alone(ini):
    _store_raw_lattice(ini, json.dumps({"across": 8, "shift": -1}))

    assert settings_over(ini).tiling_lattice == TilingLattice(8, None, 0)


@pytest.mark.parametrize("text", ['[16, 16, 4]', "{not json"])
def test_a_tiling_lattice_that_is_not_an_object_reads_as_all_defaults(ini, text):
    _store_raw_lattice(ini, text)

    assert settings_over(ini).tiling_lattice == TilingLattice()


def test_a_default_tiling_lattice_removes_its_key(ini):
    """Diff-only, `slicer_grid`'s rule: a stored default would pin it."""
    written = settings_over(ini)
    written.tiling_lattice = TilingLattice()
    assert written.backend.contains(KEY_TILING_LATTICE) is False

    written.tiling_lattice = TilingLattice(16, 24, 8)
    assert written.backend.contains(KEY_TILING_LATTICE) is True
    written.tiling_lattice = TilingLattice()
    written.flush()

    assert written.backend.contains(KEY_TILING_LATTICE) is False
    fresh = QSettings(str(ini), QSettings.IniFormat)
    assert fresh.contains(KEY_TILING_LATTICE) is False


# Control: the setter writing every field, defaults included, stores
# `{"across": 16, "down": null, "shift": 0}` here: red.
def test_a_tiling_lattice_stores_only_the_entries_off_their_default(ini):
    written = settings_over(ini)
    written.tiling_lattice = TilingLattice(across=16)
    written.flush()

    fresh = QSettings(str(ini), QSettings.IniFormat)
    assert json.loads(fresh.value(KEY_TILING_LATTICE)) == {"across": 16}
    assert settings_over(ini).tiling_lattice == TilingLattice(across=16)


def test_the_constrain_key_defaults_round_trips_and_rejects_unknowns(ini):
    from daubed.ui.settings import (
        CONSTRAIN_MODIFIERS,
        DEFAULT_CONSTRAIN_MODIFIER,
        KEY_CONSTRAIN_MODIFIER,
    )

    assert settings_over(ini).constrain_modifier == DEFAULT_CONSTRAIN_MODIFIER == "shift"
    for name in CONSTRAIN_MODIFIERS:
        written = settings_over(ini)
        written.set_constrain_modifier(name)
        written.flush()
        assert settings_over(ini).constrain_modifier == name
    written = settings_over(ini)
    with pytest.raises(ValueError, match="unknown constrain key"):
        written.set_constrain_modifier("meta")
    written.backend.setValue(KEY_CONSTRAIN_MODIFIER, "meta")
    assert written.constrain_modifier == "shift"
    written.clear_constrain_modifier()
    written.flush()
    assert not QSettings(str(ini), QSettings.IniFormat).contains(KEY_CONSTRAIN_MODIFIER)


def test_constrain_modifiers_agrees_with_the_canvas():
    from daubed.ui import canvas_widget
    from daubed.ui.settings import CONSTRAIN_MODIFIERS

    assert CONSTRAIN_MODIFIERS == canvas_widget.CONSTRAIN_SLOTS
