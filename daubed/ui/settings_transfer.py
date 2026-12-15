"""Settings files: the global preferences, tool defaults, key, wheel and
Constrain-key bindings and favourite colours, exported to one JSON file and
imported back, on this machine or another.

**Four sections, named after where their settings are edited.** Preferences
(the General, Appearance, Theme and Canvas tabs, the toolbar label mode,
the default palette order, the rulers toggle and the ruler steps), Tool
defaults, Key and wheel
bindings, and Favourite colours. Everything else in the store is in
`EXCLUDED`, each key with the reason it does not travel: window layout and
recent files are about this screen and this disk, remembered dialog answers
are last-used state rather than preferences, and the addon and script consent
pairs never travel at all, since a file that could carry them would approve
code to run on whatever machine imported it. A file naming one gets "unknown
setting" like any other unknown name. A test requires every `KEY_*` constant
in `settings` to be in exactly one table here or in `EXCLUDED`, so a new key
cannot be left out by accident.

**Export is diff-only per setting.** A scalar is written only when it differs
from this build's default, and the two blobs are written as their pruned
override sets, the same rule the store keeps for them. A fresh install exports
empty sections. That is what lets a later build's changed default reach a
user who imports an old file: under Replace, below, a setting the file leaves
out takes the importing build's default.

**Import merges across sections and replaces within one.** The summary lists
each section the file holds with a checkbox. A checked section takes the
file's values and sends every setting of that section the file leaves out to
its default; an unchecked section is untouched. Two kinds of entry are kept
regardless: key bindings for commands not installed in this session, and
tool defaults under a tool name nothing answers to, since Replace covers what
this build can show and those it cannot.

**Every value is validated explicitly, and nothing is clamped or guessed.**
The getters in `settings` degrade a bad stored value to a default, which is
right for a config file and wrong here, where a bad value has to be reported
rather than silently becoming something else. A value is skipped and listed
unless its JSON type matches (a bool never counts as an int), it passes its
row's own check, and it reads back unchanged through the real getter over a
scratch store. A tool default must be an option the tool *owns*
(`tools.defaults.owned_options`), which keeps the selection tools' shared mode
out of any one tool's entry.

**A file is refused whole only when it is not a settings file**: over the
size cap, not UTF-8, not JSON, `NaN` or `Infinity`, too deeply nested, not an
object, the wrong `format`, a `version` other than 1, or a section of the
wrong JSON kind. Anything less is skipped and reported.

**Compatibility.** Adding a setting needs no version bump: an older build
reports the new name as unknown and imports the rest. Changing the shape of a
setting that already exists needs `version: 2`, and a build refuses a version
it does not read, by number, as the theme reader does.

**An active imported theme travels embedded**, as the same object a theme
file holds, because its name on this machine (`user:<file stem>`) means
nothing on another. A built-in theme travels as its name.

Lives in `ui/` because `WindowSettings` imports `QSettings`, but uses no
widgets: everything here runs over a `WindowSettings` without a window.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QSettings
from PyQt5.QtGui import QKeySequence

from daubed import __version__, theme_store
from daubed.addons import user_data_dir
from daubed.core.favourites import CAPACITY, FavouriteColours, from_hex
from daubed.core.palette_sort import SORT_MODES
from daubed.io import atomic
from daubed.render.viewport import parse_pixel_aspect
from daubed.ui import command_registry
from daubed.ui import settings as s
from daubed.ui.settings import WindowSettings

FORMAT = "daubED settings"
VERSION = 1

#: What an export is named by default. Import takes any file.
EXPORT_SUFFIX = ".daubed-settings.json"

#: A large macro set's bindings are a few KiB, so this is generous.
MAX_FILE_BYTES = 256 * 1024

ENV_BACKUP_PATH = "DAUBED_SETTINGS_BACKUP_PATH"
BACKUP_PREFIX = "before-import-"
#: How many backups the folder keeps, newest first, with their theme copies.
BACKUP_KEEP = 5

PREFERENCES = "preferences"
TOOLS = "tools"
BINDINGS = "bindings"
FAVOURITES = "favourites"
#: Each section's title in the summary, in file and summary order.
SECTION_TITLES = {
    PREFERENCES: "Preferences",
    TOOLS: "Tool defaults",
    BINDINGS: "Key and wheel bindings",
    FAVOURITES: "Favourite colours",
}
SECTIONS = tuple(SECTION_TITLES)
THEME = "theme"
_TOP_LEVEL_KEYS = (
    "format", "version", "exported_by", PREFERENCES, THEME, TOOLS, BINDINGS, FAVOURITES
)

#: The wheel rows' names, as the Keybinds tab shows them. Repeated here
#: rather than imported, so this module does not pull in the dialog's widgets.
WHEEL_SLOT_LABELS = {
    "plain": "Wheel",
    "ctrl": "Ctrl + Wheel",
    "shift": "Shift + Wheel",
    "alt": "Alt + Wheel",
}
#: The wheel actions' names, as the same tab's combos show them, repeated
#: for the same reason.
WHEEL_ACTION_LABELS = {
    "scroll-vertical": "Scroll vertically",
    "zoom": "Zoom",
    "scroll-horizontal": "Scroll horizontally",
    "tool-size": "Adjust tool size",
}
#: The Constrain key's choices, as the same tab's combo shows them.
CONSTRAIN_LABELS = {"shift": "Shift", "ctrl": "Ctrl", "alt": "Alt"}
#: The Constrain row's name in the change summary.
CONSTRAIN_TITLE = "Constrain key"

_RGB = re.compile(r"#[0-9a-fA-F]{6}")
_RGBA = re.compile(r"#[0-9a-fA-F]{8}")


class SettingsFileError(ValueError):
    """A file is not a settings file this build can read."""


class SettingsImportPartial(RuntimeError):
    """An import stopped part-way. `backup` restores what was there before."""

    def __init__(self, backup: Path, cause: BaseException) -> None:
        super().__init__(f"{cause}")
        self.backup = backup
        self.cause = cause


class MemoryBackend:
    """A dict-backed stand-in for `QSettings`, with exactly what
    `WindowSettings` calls. Used as the scratch store a value's round trip
    is checked against, and for the defaults."""

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        self._values = dict(values or {})

    def value(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def setValue(self, key: str, value: Any) -> None:  # noqa: N802 - Qt's name
        self._values[key] = value

    def remove(self, key: str) -> None:
        self._values.pop(key, None)

    def contains(self, key: str) -> bool:
        return key in self._values

    def allKeys(self) -> list[str]:  # noqa: N802 - Qt's name
        return list(self._values)

    def sync(self) -> None:
        pass

    def status(self):
        return QSettings.NoError

    def fileName(self) -> str:  # noqa: N802 - Qt's name
        return ""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_pair(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(_is_int(v) for v in value)


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "bool": lambda value: isinstance(value, bool),
    "int": _is_int,
    "str": lambda value: isinstance(value, str),
    "pair": _is_pair,
    "object": lambda value: isinstance(value, dict),
    "list": lambda value: isinstance(value, list),
}
_TYPE_WORDS = {
    "bool": "true or false",
    "int": "a whole number",
    "str": "text",
    "pair": "a pair of whole numbers",
    "object": "an object",
    "list": "a list",
}


def _within(low: int, high: int) -> Callable[[Any], bool]:
    return lambda value: low <= value <= high


def _one_of(values: Iterable[Any]) -> Callable[[Any], bool]:
    allowed = tuple(values)
    return lambda value: value in allowed


def _new_image_size_ok(value: list[int]) -> bool:
    # The dialog's own spin limit; imported here to keep widgets out of this
    # module's import.
    from daubed.ui.geometry_dialog import MAX_DIMENSION

    return all(1 <= part <= MAX_DIMENSION for part in value)


def _calls(method: str) -> Callable[[Any, Any], None]:
    return lambda window, value: getattr(window, method)(value)


def _onion(name: str) -> Callable[[Any, Any], None]:
    return lambda window, value: window.set_onion_preference(name, value)


def _always(_value: Any) -> bool:
    return True


@dataclass(frozen=True)
class Setting:
    """One setting a file can carry.

    `name` is what the file calls it: a `WindowSettings` property name in
    Preferences, and the format's own short name in the other sections.
    `keys` are the store keys it covers, which is what the completeness test
    reads. `apply(window, value)` is the `MainWindow` setter the Preferences
    dialog drives, so an import and the dialog take one path. `read` and
    `store` are the store-level getter and setter, defaulting to the property
    called `name`."""

    name: str
    section: str
    keys: tuple[str, ...]
    json_type: str
    label: str
    validate: Callable[[Any], bool] = _always
    apply: Callable[[Any, Any], None] | None = None
    read: Callable[[WindowSettings], Any] | None = None
    store: Callable[[WindowSettings, Any], None] | None = None

    def read_from(self, settings: WindowSettings) -> Any:
        if self.read is not None:
            return self.read(settings)
        value = getattr(settings, self.name)
        return list(value) if isinstance(value, tuple) else value

    def store_into(self, settings: WindowSettings, value: Any) -> None:
        if self.store is not None:
            self.store(settings, value)
        else:
            setattr(settings, self.name, tuple(value) if self.json_type == "pair" else value)


def _pref(name, keys, json_type, label, validate=_always, apply=None) -> Setting:
    return Setting(
        name=name,
        section=PREFERENCES,
        keys=keys,
        json_type=json_type,
        label=label,
        validate=validate,
        apply=apply or _calls(f"set_{name}"),
    )


#: In the order the Preferences dialog shows them, General first.
PREFERENCES_TABLE: tuple[Setting, ...] = (
    _pref(
        "new_image_size",
        (s.KEY_NEW_IMAGE_WIDTH, s.KEY_NEW_IMAGE_HEIGHT),
        "pair",
        "New image size",
        _new_image_size_ok,
        lambda window, value: window.set_new_image_size(*value),
    ),
    _pref(
        "new_image_white_background",
        (s.KEY_NEW_IMAGE_WHITE_BACKGROUND,),
        "bool",
        "Fill new images with white",
    ),
    _pref(
        "new_image_skip_dialog",
        (s.KEY_NEW_IMAGE_SKIP_DIALOG,),
        "bool",
        "Skip the File > New dialog",
    ),
    _pref(
        "new_image_open_on_last",
        (s.KEY_NEW_IMAGE_OPEN_ON_LAST,),
        "bool",
        "Open the File > New dialog on the last answer",
    ),
    _pref(
        "reopen_activates_existing",
        (s.KEY_REOPEN_ACTIVATES_EXISTING,),
        "bool",
        "Switch to the open copy of a file",
    ),
    _pref(
        "open_indexed_as_truecolour",
        (s.KEY_OPEN_AS_TRUECOLOUR,),
        "bool",
        "Open indexed images in truecolour",
    ),
    _pref(
        "open_indexed_native_as_truecolour",
        (s.KEY_OPEN_NATIVE_AS_TRUECOLOUR,),
        "bool",
        "Also open indexed .daub files in truecolour",
    ),
    _pref(
        "open_tagged_profile",
        (s.KEY_OPEN_TAGGED_PROFILE,),
        "str",
        "Images tagged with another colour profile",
        _one_of(s.OPEN_TAGGED_PROFILE_MODES),
    ),
    _pref(
        "recent_limit", (s.KEY_RECENT_LIMIT,), "int", "Recent files to keep",
        _within(s.MIN_RECENT_LIMIT, s.MAX_RECENT_LIMIT),
    ),
    _pref(
        "doom_picture_transparent_index",
        (s.KEY_DOOM_PICTURE_TRANSPARENT_INDEX,),
        "int",
        "Doom picture transparent index",
        _within(0, 255),
    ),
    _pref(
        "confirm_discard",
        (s.KEY_CONFIRM_DISCARD,),
        "bool",
        "Ask before discarding unsaved changes",
    ),
    _pref(
        "default_primary_colour",
        (s.KEY_DEFAULT_PRIMARY_COLOUR,),
        "str",
        "Default primary colour",
        _RGBA.fullmatch,
    ),
    _pref(
        "default_secondary_colour",
        (s.KEY_DEFAULT_SECONDARY_COLOUR,),
        "str",
        "Default secondary colour",
        _RGBA.fullmatch,
    ),
    _pref(
        "levels_gamma_numbering",
        (s.KEY_LEVELS_GAMMA_NUMBERING,),
        "str",
        "Levels gamma numbering",
        _one_of(s.LEVELS_GAMMA_NUMBERINGS),
    ),
    _pref(
        "window_theme",
        (s.KEY_WINDOW_THEME,),
        "str",
        "Theme",
        # Built-ins only: an imported theme's name is a file stem on the
        # machine that exported it, so it travels embedded instead.
        _one_of(s.WINDOW_THEMES),
    ),
    _pref(
        "tool_icon_size", (s.KEY_TOOL_ICON_SIZE,), "int", "Tool icon size",
        _one_of(s.TOOL_ICON_SIZES),
    ),
    _pref(
        "document_thumbnail_size",
        (s.KEY_DOCUMENT_THUMBNAIL_SIZE,),
        "int",
        "Document strip thumbnail size",
        _within(s.MIN_DOCUMENT_THUMBNAIL_SIZE, s.MAX_DOCUMENT_THUMBNAIL_SIZE),
    ),
    _pref(
        "layer_thumbnail_size",
        (s.KEY_LAYER_THUMBNAIL_SIZE,),
        "int",
        "Layers panel thumbnail size",
        lambda value: value == s.LAYER_THUMBNAILS_OFF
        or s.MIN_LAYER_THUMBNAIL_SIZE <= value <= s.MAX_LAYER_THUMBNAIL_SIZE,
    ),
    _pref(
        "favourite_rows", (s.KEY_FAVOURITE_ROWS,), "int", "Favourite palette rows",
        _within(s.MIN_FAVOURITE_ROWS, s.MAX_FAVOURITE_ROWS),
    ),
    _pref(
        "favourite_columns", (s.KEY_FAVOURITE_COLUMNS,), "int",
        "Favourite palette columns",
        _within(s.MIN_FAVOURITE_COLUMNS, s.MAX_FAVOURITE_COLUMNS),
    ),
    _pref(
        "keep_favourites", (s.KEY_KEEP_FAVOURITES,), "bool",
        "Keep favourite colours between runs",
    ),
    _pref(
        "colour_readout_mode", (s.KEY_COLOUR_READOUT_MODE,), "str",
        "Status bar colour readout", _one_of(s.COLOUR_READOUT_MODES),
    ),
    _pref(
        "open_zoom_mode", (s.KEY_OPEN_ZOOM_MODE,), "str", "Open new documents at",
        _one_of(s.OPEN_ZOOM_MODES),
    ),
    _pref(
        "zoom_interpolation", (s.KEY_ZOOM_INTERPOLATION,), "str", "Zoom smoothing",
        _one_of(s.ZOOM_INTERPOLATION_MODES),
    ),
    _pref(
        "show_brush_outline", (s.KEY_SHOW_BRUSH_OUTLINE,), "bool",
        "Brush outline at the pointer", apply=_calls("set_brush_outline"),
    ),
    _pref(
        "show_tool_icon_cursor", (s.KEY_SHOW_TOOL_ICON_CURSOR,), "bool",
        "Tool icon at the pointer", apply=_calls("set_tool_icon_cursor"),
    ),
    _pref(
        "selection_shade_colour", (s.KEY_SELECTION_SHADE_COLOUR,), "str",
        "Selection tint", lambda value: value == "" or _RGB.fullmatch(value),
    ),
    _pref(
        "onion_before", (s.KEY_ONION_BEFORE,), "int", "Onion skin frames before",
        _within(s.MIN_ONION_COUNT, s.MAX_ONION_COUNT), _onion("before"),
    ),
    _pref(
        "onion_after", (s.KEY_ONION_AFTER,), "int", "Onion skin frames after",
        _within(s.MIN_ONION_COUNT, s.MAX_ONION_COUNT), _onion("after"),
    ),
    _pref(
        "onion_opacity", (s.KEY_ONION_OPACITY,), "int", "Onion skin opacity",
        _within(s.MIN_ONION_OPACITY, s.MAX_ONION_OPACITY), _onion("opacity"),
    ),
    _pref("onion_tint", (s.KEY_ONION_TINT,), "bool", "Onion skin tint", apply=_onion("tint")),
    _pref("onion_wrap", (s.KEY_ONION_WRAP,), "bool", "Onion skin wrap", apply=_onion("wrap")),
    _pref(
        "toolbar_label_mode", (s.KEY_TOOLBAR_LABEL_MODE,), "str", "Toolbar labels",
        _one_of(s.TOOLBAR_LABEL_MODES),
    ),
    _pref(
        "default_palette_sort_mode", (s.KEY_DEFAULT_PALETTE_SORT_MODE,), "str",
        "Default palette order", _one_of(SORT_MODES),
    ),
    _pref("show_rulers", (s.KEY_SHOW_RULERS,), "bool", "Rulers"),
    _pref(
        "aspect_corrected_view", (s.KEY_ASPECT_CORRECTED_VIEW,), "bool",
        "Aspect-corrected view",
    ),
    _pref(
        "pixel_aspect", (s.KEY_PIXEL_ASPECT,), "str", "Pixel aspect",
        validate=lambda value: isinstance(value, str) and parse_pixel_aspect(value) is not None,
        # The window keeps the shape as a Fraction, and choosing it there
        # turns the view on; an import sets the two apart, as the file says.
        apply=lambda window, value: window.set_pixel_aspect_choice(parse_pixel_aspect(value)),
    ),
    _pref(
        "ruler_steps", (s.KEY_RULER_STEPS,), "str", "Ruler steps",
        _one_of(s.RULER_STEP_MODES),
    ),
    _pref("show_tile_copies", (s.KEY_SHOW_TILE_COPIES,), "bool", "Show tile copies"),
    _pref("tile_no_overpaint", (s.KEY_TILE_NO_OVERPAINT,), "bool", "Tiling: no overpainting"),
    _pref("wrap_tool_options", (s.KEY_WRAP_TOOL_OPTIONS,), "bool", "Wrap tool options"),
    _pref(
        "dialog_tile_copies", (s.KEY_DIALOG_TILE_COPIES,), "bool", "Effect dialogs: tile copies",
    ),
)


def _combine_choices() -> tuple[str, ...]:
    return tuple(choice for choice, _label in s._combine_option().choices)


def _shift_aspect_choices() -> tuple[str, ...]:
    from daubed.tools.frame import SHIFT_ASPECT_OPTION

    return tuple(choice for choice, _label in SHIFT_ASPECT_OPTION.choices)


def _shift_aspect_override(value: str) -> str | None:
    # None at the default, so an import keeps the store to the diff too.
    from daubed.tools.frame import shift_aspect_override

    return shift_aspect_override(value)


def _is_tool(value: str) -> bool:
    from daubed.tools import TOOL_CLASSES

    return value in TOOL_CLASSES


TOOLS_TABLE: tuple[Setting, ...] = (
    # Validated per option, below: the table row only says what it covers.
    Setting("defaults", TOOLS, (s.KEY_TOOL_DEFAULTS,), "object", "Tool option defaults"),
    Setting(
        "selection_mode",
        TOOLS,
        (s.KEY_DEFAULT_SELECTION_MODE,),
        "str",
        "Selection mode",
        validate=lambda value: value in _combine_choices(),
        apply=_calls("set_default_selection_mode"),
        read=lambda settings: settings.default_selection_mode,
        store=lambda settings, value: setattr(settings, "default_selection_mode", value),
    ),
    Setting(
        "startup_tool",
        TOOLS,
        (s.KEY_STARTUP_TOOL,),
        "str",
        "Startup tool",
        validate=_is_tool,
        apply=_calls("set_startup_tool"),
    ),
    Setting(
        "show_view_tools",
        TOOLS,
        (s.KEY_SHOW_VIEW_TOOLS,),
        "bool",
        "Pan and Zoom in the Tools panel",
        apply=_calls("set_show_view_tools"),
    ),
    Setting(
        "tool_size_step",
        TOOLS,
        (s.KEY_TOOL_SIZE_STEP,),
        "int",
        "Large tool size step",
        validate=_within(s.MIN_TOOL_SIZE_STEP, s.MAX_TOOL_SIZE_STEP),
        apply=_calls("set_tool_size_step"),
    ),
    Setting(
        "shift_resize_aspect",
        TOOLS,
        (s.KEY_SHIFT_RESIZE_ASPECT,),
        "str",
        "Constrain key on a resize handle keeps",
        validate=lambda value: value in _shift_aspect_choices(),
        apply=_calls("set_shift_resize_aspect"),
        store=lambda settings, value: setattr(
            settings, "shift_resize_aspect", _shift_aspect_override(value)
        ),
    ),
)

BINDINGS_TABLE: tuple[Setting, ...] = (
    Setting("keys", BINDINGS, (s.KEY_KEYBINDS,), "object", "Key bindings"),
    Setting(
        "secondary_keybinds", BINDINGS, (s.KEY_KEYBINDS_SECONDARY,),
        "object", "Secondary key bindings",
    ),
    Setting(
        "wheel",
        BINDINGS,
        (s.KEY_WHEEL_PLAIN, s.KEY_WHEEL_CTRL, s.KEY_WHEEL_SHIFT, s.KEY_WHEEL_ALT),
        "object",
        "Mouse wheel",
    ),
    Setting("constrain", BINDINGS, (s.KEY_CONSTRAIN_MODIFIER,), "str", CONSTRAIN_TITLE),
)

FAVOURITES_TABLE: tuple[Setting, ...] = (
    Setting("favourites", FAVOURITES, (s.KEY_FAVOURITE_COLOURS,), "list", "Favourite colours"),
)

TABLES = {
    PREFERENCES: PREFERENCES_TABLE,
    TOOLS: TOOLS_TABLE,
    BINDINGS: BINDINGS_TABLE,
    FAVOURITES: FAVOURITES_TABLE,
}

#: Every store key that does not travel, and why.
EXCLUDED = {
    s.KEY_GEOMETRY: "window position and size belong to this screen",
    s.KEY_STATE: "dock layout belongs to this screen and to this build's docks",
    s.KEY_DOCK_HEIGHTS: "dock layout belongs to this screen and to this build's docks",
    s.KEY_RECENT: "recent files are paths on this disk",
    s.KEY_RECENT_COMMANDS: "usage history, like recent files",
    s.KEY_DOCUMENT_GROUPS: "document groups are paths on this disk",
    s.KEY_ADDON_CONFIRMED: "a file must never approve an addon to run",
    s.KEY_SCRIPT_CONFIRMED: "a file must never approve a script to run",
    s.KEY_HIDPI_MODE: "nothing reads it yet",
    s.KEY_PALETTE_PREVIEW: "last-used dock state, and it can name a file",
    s.KEY_REFERENCE: "reference images are paths on this disk",
    s.KEY_SPRITE_CHECK_RULES: "panel state, like Palette Preview's",
    s.KEY_TILING_LATTICE: "last-used dialog answer",
    s.KEY_LAST_NEW_IMAGE_WIDTH: "last-used dialog answer",
    s.KEY_LAST_NEW_IMAGE_HEIGHT: "last-used dialog answer",
    s.KEY_LAST_NEW_IMAGE_WHITE_BACKGROUND: "last-used dialog answer",
    s.KEY_LAST_NEW_IMAGE_INDEXED: "last-used dialog answer",
    s.KEY_SLICER_MODE: "last-used dialog answer",
    s.KEY_SLICER_CELL_WIDTH: "last-used dialog answer",
    s.KEY_SLICER_CELL_HEIGHT: "last-used dialog answer",
    s.KEY_SLICER_COLUMNS: "last-used dialog answer",
    s.KEY_SLICER_ROWS: "last-used dialog answer",
    s.KEY_SLICER_MARGIN_X: "last-used dialog answer",
    s.KEY_SLICER_MARGIN_Y: "last-used dialog answer",
    s.KEY_SLICER_SPACING_X: "last-used dialog answer",
    s.KEY_SLICER_SPACING_Y: "last-used dialog answer",
    s.KEY_SLICER_SKIP_EMPTY: "last-used dialog answer",
    s.KEY_BATCH_SAVE_PATTERN: "last-used dialog answer",
    s.KEY_BATCH_SAVE_NUMBER_START: "last-used dialog answer",
    s.KEY_BATCH_SAVE_LETTER_START: "last-used dialog answer",
    s.KEY_BATCH_SAVE_FORMAT: "last-used dialog answer",
    s.KEY_SLICER_MERGE: "last-used dialog answer",
    s.KEY_SLICER_ALIGN: "last-used dialog answer",
    s.KEY_PACKER_MARGIN_X: "last-used dialog answer",
    s.KEY_PACKER_MARGIN_Y: "last-used dialog answer",
    s.KEY_PACKER_SPACING_X: "last-used dialog answer",
    s.KEY_PACKER_SPACING_Y: "last-used dialog answer",
    s.KEY_BRIGHTMAP_ANSWER: "last-used dialog answer",
}


def _by_name(table: Sequence[Setting]) -> dict[str, Setting]:
    return {row.name: row for row in table}


def defaults() -> dict[str, Any]:
    """Every row's value in an empty store, which is what a build ships."""
    empty = WindowSettings(MemoryBackend())
    return {
        row.name: row.read_from(empty)
        for row in (*PREFERENCES_TABLE, *TOOLS_TABLE[1:])
    }


def _echo(value: Any) -> str:
    # The theme reader's bounding: every value quoted back came from a file.
    return theme_store._echo(value)


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------


def _stored_tool_defaults(settings: WindowSettings) -> dict[str, dict]:
    from daubed.tools.defaults import migrate_overrides, prune_to_overrides

    return prune_to_overrides(migrate_overrides(settings.tool_defaults)[0])


def _stored_favourites(settings: WindowSettings) -> list[str]:
    return FavouriteColours.from_json_ready(settings.favourite_colours).to_json_ready()


def export_document(
    settings: WindowSettings, active_theme: theme_store.ThemeFile | None = None
) -> dict:
    """The settings file for `settings`, as a JSON-ready dict.

    `active_theme` is the imported theme the window is showing, found by the
    caller since only it knows the live palette; with an imported theme
    stored and none given, the theme is left out."""
    shipped = defaults()
    preferences = {}
    for row in PREFERENCES_TABLE:
        value = row.read_from(settings)
        if row.name == "window_theme" and value.startswith(s.USER_WINDOW_THEME_PREFIX):
            continue
        if value != shipped[row.name]:
            preferences[row.name] = value
    document: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "exported_by": __version__,
        PREFERENCES: preferences,
    }
    if settings.window_theme.startswith(s.USER_WINDOW_THEME_PREFIX) and active_theme:
        document[THEME] = theme_store.to_document(active_theme)

    tools: dict[str, Any] = {"defaults": _stored_tool_defaults(settings)}
    for row in TOOLS_TABLE[1:]:
        value = row.read_from(settings)
        if value != shipped[row.name]:
            tools[row.name] = value
    document[TOOLS] = tools

    bindings: dict[str, Any] = {
        "keys": command_registry.prune_to_overrides(settings.keybinds, 0),
        "secondary_keybinds": command_registry.prune_to_overrides(settings.secondary_keybinds, 1),
    }
    wheel = {
        slot: action
        for slot, action in settings.wheel_bindings.items()
        if action != s.DEFAULT_WHEEL_BINDINGS[slot]
    }
    if wheel:
        bindings["wheel"] = wheel
    if settings.constrain_modifier != s.DEFAULT_CONSTRAIN_MODIFIER:
        bindings["constrain"] = settings.constrain_modifier
    document[BINDINGS] = bindings

    if settings.has_favourite_colours:
        document[FAVOURITES] = _stored_favourites(settings)
    return document


def encode(document: Mapping[str, Any]) -> bytes:
    """`document` as file bytes: indented, UTF-8, keys in table order, and a
    trailing newline, so two exports of one state are byte-identical."""
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def write_export(path: str | os.PathLike, document: Mapping[str, Any]) -> None:
    """Write `document` to exactly `path`, atomically. Raises `OSError`.

    Never adds a suffix: the save dialog has already asked about overwriting
    the path it returned, and a name changed after that could replace a file
    nobody was asked about."""
    atomic.write_bytes(path, encode(document))


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SettingsFile:
    """One settings file as read, every value already validated.

    `values` holds a dict per section the file holds: Preferences by setting
    name, Tool defaults as `defaults` (known tools only), `selection_mode`,
    `startup_tool`, `tool_size_step` and `shift_resize_aspect`, Bindings as `keys` (known commands
    only) and `wheel`, Favourites as `favourites`. `kept_tools` and `kept_keys` are the entries
    for tools and commands this session does not have, stored but never
    applied. `empty` names the sections the file held as `{}` or `[]`.
    `theme_refused` says the file embedded a theme that could not be read,
    so the window theme stays as it is rather than going back to its default."""

    path: Path
    exported_by: str
    values: dict[str, dict]
    theme: theme_store.ThemeFile | None
    kept_tools: dict[str, dict]
    kept_keys: dict[str, str]
    empty: frozenset[str]
    problems: tuple[str, ...]
    theme_refused: bool = False
    kept_secondary_keys: dict[str, str] = field(default_factory=dict)

    @property
    def held(self) -> tuple[str, ...]:
        return tuple(section for section in SECTIONS if section in self.values)


def _refuse_constant(name: str) -> None:
    raise SettingsFileError(f"{name} is not a number a settings file can hold")


def _bytes_of(path: Path) -> bytes:
    """`path`'s bytes, the size checked before reading and the read capped as
    well, since the file can grow between the two."""
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise SettingsFileError("not a file")
    too_large = f"over the {MAX_FILE_BYTES // 1024} KiB a settings file may be"
    if info.st_size > MAX_FILE_BYTES:
        raise SettingsFileError(too_large)
    with open(path, "rb") as file:
        data = file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise SettingsFileError(too_large)
    return data


def _parse(data: bytes) -> dict:
    try:
        # `-sig` because the file may have been edited by hand.
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SettingsFileError(f"not UTF-8 text: {exc}") from exc
    try:
        document = json.loads(text, parse_constant=_refuse_constant)
    except SettingsFileError:
        raise
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError and an over-long integer.
        raise SettingsFileError("not readable as JSON") from exc
    if not isinstance(document, dict):
        raise SettingsFileError(
            f"a settings file holds an object, not a {type(document).__name__}"
        )
    if document.get("format") != FORMAT:
        raise SettingsFileError(
            f"not a settings file: 'format' is {_echo(document.get('format'))}"
        )
    version = document.get("version")
    if isinstance(version, bool) or version != VERSION:
        raise SettingsFileError(
            f"settings file version {_echo(version)} is not one this build reads "
            f"(it reads version {VERSION})"
        )
    for section in (PREFERENCES, TOOLS, BINDINGS):
        if section in document and not isinstance(document[section], dict):
            raise SettingsFileError(
                f"the {section!r} section is {_echo(document[section])}, not an object"
            )
    if FAVOURITES in document and not isinstance(document[FAVOURITES], list):
        raise SettingsFileError(
            f"the {FAVOURITES!r} section is {_echo(document[FAVOURITES])}, not a list"
        )
    return document


def _round_trips(row: Setting, value: Any) -> bool:
    """Whether the program would read back exactly `value` after storing it."""
    scratch = WindowSettings(MemoryBackend())
    try:
        row.store_into(scratch, value)
        return row.read_from(scratch) == value
    except (TypeError, ValueError, OverflowError, LookupError):
        return False


def _checked(row: Setting, value: Any, title: str, problems: list[str]) -> bool:
    if not _TYPE_CHECKS[row.json_type](value):
        problems.append(
            f"{title}: {row.name}: {_echo(value)} is not {_TYPE_WORDS[row.json_type]}"
        )
        return False
    if not row.validate(value) or not _round_trips(row, value):
        problems.append(
            f"{title}: {row.name}: {_echo(value)} is not a value this build accepts"
        )
        return False
    return True


def _scalars(raw: dict, table: Sequence[Setting], title: str, problems: list[str]) -> dict:
    rows = _by_name(table)
    values = {}
    for name, value in raw.items():
        row = rows.get(name)
        if row is None:
            problems.append(f"{title}: unknown setting {_echo(name)}")
        elif _checked(row, value, title, problems):
            values[name] = value
    return values


def _option_type_ok(option, value: Any) -> bool:
    from daubed.core.options import ColourOption, IndexOption
    from daubed.tools.base import BoolOption, ChoiceOption, IntOption

    if isinstance(option, BoolOption):
        return isinstance(value, bool)
    if isinstance(option, (IntOption, IndexOption)):
        return _is_int(value)
    if isinstance(option, ChoiceOption):
        return isinstance(value, str)
    if isinstance(option, ColourOption):
        return _is_colour(value)
    return False


def _is_colour(value: Any) -> bool:
    """Four whole numbers: a colour as JSON writes it, a list."""
    return isinstance(value, (list, tuple)) and len(value) == 4 and all(map(_is_int, value))


def _storable(value: Any) -> bool:
    return isinstance(value, (bool, int, str)) or _is_colour(value)


def _tool_defaults(raw: Any, problems: list[str]) -> tuple[dict, dict]:
    """`(applied, kept)`: entries for tools this session has, each option
    checked, and entries under names no tool answers to, kept as they are."""
    from daubed.tools.defaults import is_registered_tool, migrate_overrides, owned_options

    title = SECTION_TITLES[TOOLS]
    applied: dict[str, dict] = {}
    kept: dict[str, dict] = {}
    if not isinstance(raw, dict):
        problems.append(f"{title}: defaults: {_echo(raw)} is not an object")
        return applied, kept
    # An older export's names are migrated before the check, as a read of the store is.
    migrated = migrate_overrides({t: o for t, o in raw.items() if isinstance(o, dict)})[0]
    raw = {tool: migrated.get(tool, options) for tool, options in raw.items()}
    for tool, options in raw.items():
        if not isinstance(options, dict):
            problems.append(f"{title}: {_echo(tool)}: {_echo(options)} is not an object")
            continue
        if not is_registered_tool(tool):
            entry = {
                name: value
                for name, value in options.items()
                if isinstance(name, str) and _storable(value)
            }
            if len(entry) != len(options):
                problems.append(
                    f"{title}: {_echo(tool)}: {len(options) - len(entry)} values "
                    "that are not a number, text, a flag or a colour"
                )
            if entry:
                kept[tool] = entry
            continue
        owned = {option.name: option for option in owned_options(tool)}
        for name, value in options.items():
            option = owned.get(name)
            where = f"{title}: {tool}: {_echo(name)}"
            if option is None:
                problems.append(f"{where} is not an option this tool owns")
                continue
            if not option.is_built:
                problems.append(f"{where} is not available in this build")
                continue
            if _is_colour(value):
                # JSON reads a colour back as a list; the option holds a tuple.
                value = tuple(value)
            try:
                ok = _option_type_ok(option, value) and option.clamp(value) == value
            except (TypeError, ValueError, OverflowError):
                ok = False
            if not ok:
                problems.append(f"{where}: {_echo(value)} is not a value this build accepts")
                continue
            applied.setdefault(tool, {})[name] = value
    return applied, kept


def _is_key_text(text: str) -> bool:
    """`""` (unbound), a sequence Qt reads back to the same portable text, or
    one of the shipped defaults verbatim (`Delete` reads back as `Del`)."""
    if text == "":
        return True
    if QKeySequence(text).toString() == text:
        return True
    return any(text in pair for pair in command_registry.defaults().values())


def _bindings(raw: dict, problems: list[str]) -> tuple[dict, dict, dict]:
    title = SECTION_TITLES[BINDINGS]
    values: dict[str, Any] = {}
    kept: dict[str, str] = {}
    for name in raw:
        if name not in ("keys", "secondary_keybinds", "wheel", "constrain"):
            problems.append(f"{title}: unknown setting {_echo(name)}")
    known = set(command_registry.defaults())
    kept_slots = []
    for name in ("keys", "secondary_keybinds"):
        keys = raw.get(name, {})
        if not isinstance(keys, dict):
            problems.append(f"{title}: {name}: {_echo(keys)} is not an object")
            keys = {}
        applied = {}
        kept = {}
        for command_id, sequence in keys.items():
            if not isinstance(sequence, str) or not _is_key_text(sequence):
                problems.append(
                    f"{title}: {_echo(command_id)}: {_echo(sequence)} is not a key sequence"
                )
                continue
            (applied if command_id in known else kept)[command_id] = sequence
        values[name] = applied
        kept_slots.append(kept)
    wheel = raw.get("wheel", {})
    if not isinstance(wheel, dict):
        problems.append(f"{title}: wheel: {_echo(wheel)} is not an object")
        wheel = {}
    slots = {}
    for slot, action in wheel.items():
        if slot not in s.DEFAULT_WHEEL_BINDINGS:
            problems.append(f"{title}: unknown wheel slot {_echo(slot)}")
        elif action not in s.WHEEL_ACTIONS or not isinstance(action, str):
            problems.append(f"{title}: wheel {slot}: {_echo(action)} is not a wheel action")
        else:
            slots[slot] = action
    values["wheel"] = slots
    if "constrain" in raw:
        key = raw["constrain"]
        if isinstance(key, str) and key in s.CONSTRAIN_MODIFIERS:
            values["constrain"] = key
        else:
            problems.append(f"{title}: constrain: {_echo(key)} is not shift, ctrl or alt")
    return values, *kept_slots


def _favourites(raw: list, problems: list[str]) -> list[str]:
    title = SECTION_TITLES[FAVOURITES]
    kept = FavouriteColours.from_json_ready(raw).to_json_ready()
    bad = [entry for entry in raw if from_hex(entry) is None]
    for entry in bad:
        problems.append(f"{title}: {_echo(entry)} is not a #rrggbbaa colour")
    good = [entry for entry in raw if from_hex(entry) is not None]
    distinct = len({from_hex(entry) for entry in good})
    if distinct < len(good):
        problems.append(f"{title}: {len(good) - distinct} repeated colours left out")
    if distinct > CAPACITY:
        problems.append(
            f"{title}: {distinct - CAPACITY} colours past the {CAPACITY} the strip "
            "holds left out"
        )
    return kept


def read(path: str | os.PathLike) -> SettingsFile:
    """The settings in `path`, validated, or `SettingsFileError` saying why
    it is not a settings file. `OSError` if it cannot be read."""
    path = Path(path)
    document = _parse(_bytes_of(path))
    problems: list[str] = [
        f"Unknown key {_echo(key)}" for key in document if key not in _TOP_LEVEL_KEYS
    ]
    exported_by = document.get("exported_by", "")
    if not isinstance(exported_by, str):
        exported_by = ""
    values: dict[str, dict] = {}
    empty = {
        section
        for section in SECTIONS
        if section in document and document[section] in ({}, [])
    }

    theme = None
    theme_refused = False
    raw_preferences = document.get(PREFERENCES)
    if THEME in document:
        if raw_preferences is None:
            problems.append("Theme: skipped, since the file has no preferences section")
        elif "window_theme" in raw_preferences:
            problems.append("Theme: skipped, since the file also names a window_theme")
        else:
            try:
                theme = theme_store.from_document(
                    document[THEME], origin_name=theme_store.FALLBACK_NAME, path=path
                )
            except theme_store.ThemeError as exc:
                theme_refused = True
                problems.append(f"Theme: {exc}. The window theme is left as it is")
            else:
                problems += [f"Theme: {problem}" for problem in theme.problems]
    if raw_preferences is not None:
        values[PREFERENCES] = _scalars(
            raw_preferences, PREFERENCES_TABLE, SECTION_TITLES[PREFERENCES], problems
        )

    kept_tools: dict[str, dict] = {}
    if TOOLS in document:
        raw = document[TOOLS]
        tools = _scalars(
            {name: value for name, value in raw.items() if name != "defaults"},
            TOOLS_TABLE[1:],
            SECTION_TITLES[TOOLS],
            problems,
        )
        tools["defaults"], kept_tools = _tool_defaults(raw.get("defaults", {}), problems)
        values[TOOLS] = tools

    kept_keys: dict[str, str] = {}
    kept_secondary_keys: dict[str, str] = {}
    if BINDINGS in document:
        values[BINDINGS], kept_keys, kept_secondary_keys = _bindings(document[BINDINGS], problems)

    if FAVOURITES in document:
        values[FAVOURITES] = {"favourites": _favourites(document[FAVOURITES], problems)}

    return SettingsFile(
        path=path,
        exported_by=exported_by,
        values=values,
        theme=theme,
        kept_tools=kept_tools,
        kept_keys=kept_keys,
        empty=frozenset(empty),
        problems=tuple(problems),
        theme_refused=theme_refused,
        kept_secondary_keys=kept_secondary_keys,
    )


# ----------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Change:
    """One setting an import changes. `kind` says which setter applies it:
    `pref`, `theme`, `tool` (key `(tool, option)`), `tool-scalar`, `key`,
    `wheel`, `constrain` or `favourites`. `old` and `new` are for reading."""

    section: str
    kind: str
    key: Any
    label: str
    old: str
    new: str
    value: Any
    to_default: bool


@dataclass(frozen=True)
class SectionPlan:
    """What importing one section does. `notes` say what is stored without
    being applied and which values were skipped for clashing; `refused`, if
    set, is why the section cannot be imported at all."""

    section: str
    changes: tuple[Change, ...] = ()
    notes: tuple[str, ...] = ()
    store_only: bool = False
    refused: str = ""
    empty: bool = False

    @property
    def title(self) -> str:
        return SECTION_TITLES[self.section]

    @property
    def has_effect(self) -> bool:
        return not self.refused and (bool(self.changes) or self.store_only)

    def count_line(self) -> str:
        if self.refused:
            return f"{self.title}: cannot be imported. {self.refused}"
        if not self.changes:
            line = f"{self.title}: no changes"
        else:
            count = len(self.changes)
            line = f"{self.title}: {count} change{'' if count == 1 else 's'}"
            back = sum(1 for change in self.changes if change.to_default)
            if back:
                line += f", {back} back to default"
        if self.empty:
            line += " (the file's section is empty, so it resets)"
        return line


@dataclass(frozen=True)
class ImportPlan:
    """What an import will do, section by section, worked out before anything
    is written. The summary shows it and `MainWindow.import_settings` applies
    it, so the two cannot disagree. `kept_tools` and `kept_keys` are the
    store-only writes, merged into the stored blobs before any setter runs."""

    file: SettingsFile
    sections: dict[str, SectionPlan]
    kept_tools: dict[str, dict] = field(default_factory=dict)
    kept_keys: dict[str, str] = field(default_factory=dict)
    theme_replaces: bool = False
    kept_secondary_keys: dict[str, str] = field(default_factory=dict)

    def restricted_to(self, chosen: Iterable[str]) -> ImportPlan:
        """This plan with only the sections in `chosen`, and never a refused
        one."""
        chosen = set(chosen)
        sections = {
            name: plan
            for name, plan in self.sections.items()
            if name in chosen and not plan.refused
        }
        return replace(
            self,
            sections=sections,
            kept_tools=self.kept_tools if TOOLS in sections else {},
            kept_keys=self.kept_keys if BINDINGS in sections else {},
            kept_secondary_keys=self.kept_secondary_keys if BINDINGS in sections else {},
        )

    @property
    def changes(self) -> tuple[Change, ...]:
        return tuple(change for plan in self.sections.values() for change in plan.changes)

    @property
    def theme(self) -> theme_store.ThemeFile | None:
        for change in self.changes:
            if change.kind == "theme":
                return change.value
        return None


def _shown(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list) and len(value) == 2:
        return f"{value[0]}x{value[1]}"
    if _is_colour(value):
        # Clamped, so a rejected out-of-range channel still echoes as two hex digits.
        return "#" + "".join(f"{min(255, max(0, int(part))):02X}" for part in value)
    if value == "":
        return "none"
    return str(value)


def _theme_label(name: str, active: theme_store.ThemeFile | None) -> str:
    from daubed.ui import themes

    if name in themes.BY_NAME:
        return themes.BY_NAME[name].label
    if active is not None:
        return themes.display_name(active.name)
    return name.removeprefix(s.USER_WINDOW_THEME_PREFIX)


def _same_theme(one: theme_store.ThemeFile, other: theme_store.ThemeFile | None) -> bool:
    from daubed.ui import themes

    return (
        other is not None
        and themes.display_name(one.name).casefold()
        == themes.display_name(other.name).casefold()
        and one.colours == other.colours
        and one.canvas == other.canvas
    )


def _plan_preferences(
    settings: WindowSettings,
    file: SettingsFile,
    active_theme: theme_store.ThemeFile | None,
    known_themes: Sequence[theme_store.ThemeFile],
) -> tuple[SectionPlan, bool]:
    from daubed.ui import themes

    shipped = defaults()
    incoming = file.values[PREFERENCES]
    changes = []
    replaces = False
    for row in PREFERENCES_TABLE:
        old = row.read_from(settings)
        if row.name == "window_theme" and file.theme is not None:
            if _same_theme(file.theme, active_theme):
                continue
            label = themes.display_name(file.theme.name)
            replaces = theme_store.find(known_themes, label) is not None
            new = f"{label} (imported{', replaces the theme of that name' if replaces else ''})"
            changes.append(
                Change(
                    PREFERENCES, "theme", row.name, row.label,
                    _theme_label(old, active_theme), new, file.theme, False,
                )
            )
            continue
        if row.name == "window_theme" and file.theme_refused:
            continue
        new = incoming.get(row.name, shipped[row.name])
        if new == old:
            continue
        if row.name == "window_theme":
            shown_old = _theme_label(old, active_theme)
            shown_new = _theme_label(new, None)
        else:
            shown_old, shown_new = _shown(old), _shown(new)
        changes.append(
            Change(
                PREFERENCES, "pref", row.name, row.label, shown_old, shown_new,
                new, new == shipped[row.name],
            )
        )
    plan = SectionPlan(PREFERENCES, tuple(changes), empty=PREFERENCES in file.empty)
    return plan, replaces


def _plan_tools(settings: WindowSettings, file: SettingsFile) -> tuple[SectionPlan, dict]:
    from daubed.tools import TOOL_CLASSES
    from daubed.tools.defaults import migrate_overrides, owned_options

    shipped = defaults()
    incoming = file.values[TOOLS]
    file_defaults = incoming.get("defaults", {})
    stored = migrate_overrides(settings.tool_defaults)[0]
    changes = []
    for tool, builder in TOOL_CLASSES.items():
        for option in owned_options(tool):
            if not option.is_built:
                continue
            if option.name in stored.get(tool, {}):
                try:
                    old = option.clamp(stored[tool][option.name])
                except (TypeError, ValueError, OverflowError):
                    old = option.default
            else:
                old = option.default
            new = file_defaults.get(tool, {}).get(option.name, option.default)
            if new == old:
                continue
            changes.append(
                Change(
                    TOOLS, "tool", (tool, option.name),
                    f"{builder.title}: {option.label}", _shown(old), _shown(new),
                    new, new == option.default,
                )
            )
    for row in TOOLS_TABLE[1:]:
        old = row.read_from(settings)
        new = incoming.get(row.name, shipped[row.name])
        if new != old:
            changes.append(
                Change(
                    TOOLS, "tool-scalar", row.name, row.label, _shown(old), _shown(new),
                    new, new == shipped[row.name],
                )
            )
    kept = {
        tool: options
        for tool, options in file.kept_tools.items()
        if stored.get(tool) != options
    }
    notes = []
    if file.kept_tools:
        count = len(file.kept_tools)
        notes.append(
            f"{count} tool{'' if count == 1 else 's'} not installed here: "
            "their defaults are stored, not applied"
        )
    plan = SectionPlan(
        TOOLS, tuple(changes), tuple(notes), bool(kept), empty=TOOLS in file.empty
    )
    return plan, kept


def _plan_bindings(settings: WindowSettings, file: SettingsFile) -> tuple[SectionPlan, dict, dict]:
    incoming = file.values[BINDINGS]
    file_slots = (incoming.get("keys", {}), incoming.get("secondary_keybinds", {}))
    final = command_registry.defaults()
    for slot, file_keys in enumerate(file_slots):
        for cid, key in file_keys.items():
            pair = list(final[cid])
            pair[slot] = key
            final[cid] = tuple(pair)
    labels = {command.id: command.listed_label for command in command_registry.commands()}
    notes = []
    # (id, slot) of shipped defaults the live table drops because the row's
    # other slot, set by the file, holds the same key.
    dropped = set()
    for slot, file_keys in enumerate(file_slots):
        for command in command_registry.commands():
            if command.id not in file_keys:
                continue
            pair = final[command.id]
            candidate = tuple(key if index == slot else "" for index, key in enumerate(pair))
            others = dict(final)
            others[command.id] = ("", "")
            holder = command_registry.conflicts_with(command.id, candidate, others)
            if holder is None and pair[0] and command_registry._same_sequence(*pair):
                if command.id not in file_slots[1 - slot]:
                    # As at startup: the file's key stands and the shipped
                    # default it duplicates leaves the live table, unreported.
                    pair = list(pair)
                    pair[1 - slot] = ""
                    final[command.id] = tuple(pair)
                    dropped.add((command.id, 1 - slot))
                    continue
                holder = (command.id, 1 - slot)
            if holder is not None:
                notes.append(
                    f"{command.listed_label}: {pair[slot]} is already bound to "
                    f"{labels[holder[0]]} ({('primary', 'secondary')[holder[1]]}), "
                    "so it keeps its default"
                )
                pair = list(pair)
                pair[slot] = command_registry.default_for(command.id)[slot]
                final[command.id] = tuple(pair)
    refused = ""
    for command_id, sequence in final.items():
        holder = command_registry.conflicts_with(command_id, sequence, final)
        if holder is not None:
            refused = (
                f"{labels[command_id]} and {labels[holder[0]]} would share a key, "
                "and two commands sharing a key both stop working."
            )
            break
    current, _ = command_registry.resolve(settings.keybinds, settings.secondary_keybinds)
    changes = []
    for command in command_registry.commands():
        for slot, prop in enumerate(("keybinds", "secondary_keybinds")):
            old, new = current[command.id][slot], final[command.id][slot]
            stored = getattr(settings, prop)
            if (command.id, slot) in dropped:
                # Stored as no override at all, like the file; only an override
                # the store holds needs a change, and it goes back to the default.
                default = command_registry.default_for(command.id)[slot]
                if stored.get(command.id, default) != default:
                    changes.append(
                        Change(
                            BINDINGS, ("key", "key-secondary")[slot], command.id,
                            f"{command.listed_label} {('primary', 'secondary')[slot]} key",
                            old or "unbound", "unbound", default, False,
                        )
                    )
                continue
            if old != new or stored.get(command.id, new) != new:
                changes.append(
                    Change(
                        BINDINGS, ("key", "key-secondary")[slot], command.id,
                        f"{command.listed_label} {('primary', 'secondary')[slot]} key",
                        old or "unbound", new or "unbound", new,
                        new == command_registry.default_for(command.id)[slot],
                    )
                )
    wheel = incoming.get("wheel", {})
    current_wheel = settings.wheel_bindings
    for slot, default in s.DEFAULT_WHEEL_BINDINGS.items():
        old, new = current_wheel[slot], wheel.get(slot, default)
        if old != new:
            changes.append(
                Change(
                    BINDINGS, "wheel", slot, WHEEL_SLOT_LABELS[slot],
                    WHEEL_ACTION_LABELS[old], WHEEL_ACTION_LABELS[new], new,
                    new == default,
                )
            )
    old = settings.constrain_modifier
    new = incoming.get("constrain", s.DEFAULT_CONSTRAIN_MODIFIER)
    if old != new:
        changes.append(
            Change(
                BINDINGS, "constrain", "constrain", CONSTRAIN_TITLE,
                CONSTRAIN_LABELS[old], CONSTRAIN_LABELS[new], new,
                new == s.DEFAULT_CONSTRAIN_MODIFIER,
            )
        )
    stored = settings.keybinds
    kept = {
        command_id: sequence
        for command_id, sequence in file.kept_keys.items()
        if stored.get(command_id) != sequence
    }
    kept_secondary = {
        cid: key for cid, key in file.kept_secondary_keys.items()
        if settings.secondary_keybinds.get(cid) != key
    }
    if file.kept_keys or file.kept_secondary_keys:
        count = len(file.kept_keys) + len(file.kept_secondary_keys)
        notes.append(
            f"{count} binding{'' if count == 1 else 's'} for commands not installed "
            "here: stored, not applied"
        )
    plan = SectionPlan(
        BINDINGS, tuple(changes), tuple(notes), bool(kept or kept_secondary), refused,
        empty=BINDINGS in file.empty,
    )
    return plan, kept, kept_secondary


def _plan_favourites(settings: WindowSettings, file: SettingsFile) -> SectionPlan:
    new = file.values[FAVOURITES]["favourites"]
    old = _stored_favourites(settings) if settings.has_favourite_colours else None
    changes = ()
    if new != old:
        shown_old = "none stored" if old is None else f"{len(old)} colours"
        changes = (
            Change(
                FAVOURITES, "favourites", "favourites", "Favourite colours",
                shown_old, f"{len(new)} colours", new, False,
            ),
        )
    return SectionPlan(FAVOURITES, changes, empty=FAVOURITES in file.empty)


def plan_import(
    settings: WindowSettings,
    file: SettingsFile,
    sections: Iterable[str] | None = None,
    *,
    active_theme: theme_store.ThemeFile | None = None,
    known_themes: Sequence[theme_store.ThemeFile] = (),
) -> ImportPlan:
    """What importing `sections` of `file` into `settings` would change,
    without changing anything. `sections` defaults to every one the file
    holds; one the file does not hold plans nothing.

    `active_theme` is the imported theme the window is showing, if any, and
    `known_themes` the themes folder, for saying whether an embedded theme
    replaces one of the same name."""
    wanted = set(file.held if sections is None else sections) & set(file.held)
    planned: dict[str, SectionPlan] = {}
    kept_tools: dict[str, dict] = {}
    kept_keys: dict[str, str] = {}
    kept_secondary_keys: dict[str, str] = {}
    replaces = False
    for section in SECTIONS:
        if section not in wanted:
            continue
        if section == PREFERENCES:
            planned[section], replaces = _plan_preferences(
                settings, file, active_theme, known_themes
            )
        elif section == TOOLS:
            planned[section], kept_tools = _plan_tools(settings, file)
        elif section == BINDINGS:
            planned[section], kept_keys, kept_secondary_keys = _plan_bindings(settings, file)
        else:
            planned[section] = _plan_favourites(settings, file)
    return ImportPlan(file, planned, kept_tools, kept_keys, replaces, kept_secondary_keys)


# ----------------------------------------------------------------------
# Applying, at the store
# ----------------------------------------------------------------------


def write_store_only(settings: WindowSettings, plan: ImportPlan) -> None:
    """Merge the entries this session cannot apply into the stored blobs:
    read, merge, prune, write. Run before any setter, so the setters' own
    read-modify-write keeps them."""
    from daubed.tools.defaults import migrate_overrides, prune_to_overrides

    if plan.kept_tools:
        stored = migrate_overrides(settings.tool_defaults)[0]
        stored.update(plan.kept_tools)
        settings.tool_defaults = prune_to_overrides(stored)
    for slot, (prop, kept) in enumerate((("keybinds", plan.kept_keys),
                                       ("secondary_keybinds", plan.kept_secondary_keys))):
        if kept:
            stored = getattr(settings, prop)
            stored.update(kept)
            setattr(settings, prop, command_registry.prune_to_overrides(stored, slot))


def _row(change: Change) -> Setting:
    return _by_name(TABLES[change.section])[change.key]


def apply_to_store(settings: WindowSettings, plan: ImportPlan) -> None:
    """Apply `plan` to a store with no window behind it: the store-only
    writes, then each change's effect on the store. An embedded theme is not
    applied here, since installing one needs the window. The window itself
    never calls this: it goes through its own setters."""
    from daubed.tools.defaults import migrate_overrides, prune_to_overrides

    write_store_only(settings, plan)
    for change in plan.changes:
        if change.kind in ("pref", "tool-scalar"):
            _row(change).store_into(settings, change.value)
        elif change.kind == "tool":
            tool, option = change.key
            stored = migrate_overrides(settings.tool_defaults)[0]
            stored.setdefault(tool, {})[option] = change.value
            settings.tool_defaults = prune_to_overrides(stored)
        elif change.kind in ("key", "key-secondary"):
            slot = int(change.kind == "key-secondary")
            prop = ("keybinds", "secondary_keybinds")[slot]
            stored = getattr(settings, prop)
            stored[change.key] = change.value
            setattr(settings, prop, command_registry.prune_to_overrides(stored, slot))
        elif change.kind == "wheel":
            if change.to_default:
                settings.clear_wheel_binding(change.key)
            else:
                settings.set_wheel_binding(change.key, change.value)
        elif change.kind == "constrain":
            if change.to_default:
                settings.clear_constrain_modifier()
            else:
                settings.set_constrain_modifier(change.value)
        elif change.kind == "favourites":
            settings.favourite_colours = list(change.value)


def apply_change(window, change: Change) -> None:
    """Apply one change through the `MainWindow` setter the Preferences
    dialog drives. An embedded theme is installed before this runs."""
    if change.kind in ("pref", "tool-scalar"):
        _row(change).apply(window, change.value)
    elif change.kind == "tool":
        window.set_tool_option_default(*change.key, change.value)
    elif change.kind in ("key", "key-secondary"):
        window.set_keybind(change.key, int(change.kind == "key-secondary"), change.value)
    elif change.kind == "wheel":
        window.set_wheel_binding(change.key, change.value)
    elif change.kind == "constrain":
        window.set_constrain_modifier(change.value)
    elif change.kind == "favourites":
        window.set_favourite_colours(FavouriteColours.from_json_ready(change.value))


# ----------------------------------------------------------------------
# Backups
# ----------------------------------------------------------------------


def backup_root(env: Mapping[str, str] | None = None) -> Path:
    """The backups folder: `DAUBED_SETTINGS_BACKUP_PATH` if set, otherwise
    `settings-backups/` under the per-user data directory. Not created here."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_BACKUP_PATH, "")
    if override:
        return Path(override)
    return user_data_dir(environ) / "settings-backups"


_BACKUP_NAME = re.compile(
    rf"{re.escape(BACKUP_PREFIX)}(\d{{8}}-\d{{6}})-(\d+){re.escape(EXPORT_SUFFIX)}"
)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _backup_stem(path: Path) -> str:
    """`before-import-<stamp>-<n>`, which every file of one backup starts with."""
    return path.name[: -len(EXPORT_SUFFIX)]


def write_backup(document: Mapping[str, Any], root: Path | None = None) -> Path:
    """Write `document` as a new backup and keep only the newest
    `BACKUP_KEEP`. Returns its path. Raises `OSError` if it cannot be written;
    pruning never raises, since by then the backup exists."""
    root = backup_root() if root is None else Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    taken = {entry.name.split(".", 1)[0] for entry in root.iterdir()}
    counter = 1
    while f"{BACKUP_PREFIX}{stamp}-{counter}" in taken:
        counter += 1
    path = root / f"{BACKUP_PREFIX}{stamp}-{counter}{EXPORT_SUFFIX}"
    atomic.write_bytes(path, encode(document))
    _prune_backups(root, path)
    return path


def backup_theme(backup: Path, theme_file: Path) -> Path:
    """Copy a theme file an import is about to replace beside `backup`, as
    `<backup stem>.<theme stem>.json`. Raises `OSError`."""
    target = backup.parent / f"{_backup_stem(backup)}.{theme_file.stem}{theme_store.SUFFIX}"
    atomic.write_bytes(target, Path(theme_file).read_bytes())
    return target


def _prune_backups(root: Path, written: Path) -> None:
    """Keep `written` and the newest `BACKUP_KEEP - 1` others. `written` is
    never a candidate: ranking is by local-time name stamp, so after the clock
    steps back it would sort oldest and be deleted before the import ran."""
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    backups = []
    for entry in entries:
        match = _BACKUP_NAME.fullmatch(entry.name)
        if match and entry.name != written.name:
            backups.append(((match.group(1), int(match.group(2))), entry))
    backups.sort(reverse=True)
    for _key, old in backups[BACKUP_KEEP - 1 :]:
        stem = f"{_backup_stem(old)}."
        for entry in entries:
            if entry.name.startswith(stem):
                try:
                    entry.unlink()
                except OSError:
                    pass


__all__ = [
    "BACKUP_KEEP",
    "BINDINGS",
    "ENV_BACKUP_PATH",
    "EXCLUDED",
    "EXPORT_SUFFIX",
    "FAVOURITES",
    "FORMAT",
    "MAX_FILE_BYTES",
    "PREFERENCES",
    "SECTIONS",
    "SECTION_TITLES",
    "TABLES",
    "TOOLS",
    "VERSION",
    "Change",
    "ImportPlan",
    "MemoryBackend",
    "SectionPlan",
    "Setting",
    "SettingsFile",
    "SettingsFileError",
    "SettingsImportPartial",
    "apply_change",
    "apply_to_store",
    "backup_root",
    "backup_theme",
    "defaults",
    "encode",
    "export_document",
    "plan_import",
    "read",
    "write_backup",
    "write_export",
    "write_store_only",
]
