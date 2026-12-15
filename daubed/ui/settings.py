"""Persisted UI preferences: window layout, recent files, and declared slots
for preferences that have no dialog yet.

**The QSettings is injected, never constructed here** (except by `for_app`,
which is what the application itself calls). The test suite builds and closes a
main window dozens of times; the moment closing one saves layout state and
opening one restores it, a shared settings file lets one test's floated dock
leak into the next. That is order-dependent flakiness which surfaces weeks
later, in whichever test happens to run second. Injection makes each test's
storage its own file, and `settings=None` at the window means "persist
nothing", which is also the honest default for a window nobody asked to
persist.

Two preferences get **keys and defaults but no UI**: custom key bindings and
HiDPI mode. Declaring the key without a dialog is the settings-layer version
of this project's convention that an unbuilt module declares intent without
declaring API: the storage contract is fixed now, so adding the dialog later
does not migrate anyone's config.

Nothing here raises on a broken config. An unwritable directory, an absent
file and a corrupt file all degrade to defaults and a False return, because
losing a saved layout is an annoyance and refusing to start is not.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path

from PyQt5.QtCore import QByteArray, QSettings

from daubed.core import brightmap
from daubed.core.palette_sort import DEFAULT_SORT_MODE, SORT_MODES
from daubed.core.sprite_check import read_switches
from daubed.io import formats
from daubed.io.doom_codec import DEFAULT_TRANSPARENT_INDEX
from daubed.ops.levels import GAMMA_NUMBERINGS
from daubed.render.ruler_ticks import RULER_STEP_MODES
from daubed.render.viewport import PIXEL_ASPECT_TALL, parse_pixel_aspect

#: Passed to `saveState`/`restoreState`. Qt embeds it in the blob and refuses
#: to restore a blob carrying a different one, wholesale rather than partially.
#:
#: **Bump this whenever the set of docks or toolbars changes, or when their
#: default arrangement does.** Without a bump on the first, a saved layout from
#: a build with fewer docks restores "successfully" and silently swallows the
#: new ones. Without a bump on the second, a new default is invisible to
#: everyone who has already run the program once, which is the harder failure
#: to notice, because their window looks fine, just not like the one that
#: shipped.
#:
#: Rejecting a state blob costs the user almost nothing, and measurably less
#: than it looks: `restoreGeometry` reads a **separate key and carries no
#: version**, so a bump resets the dock arrangement while window size and
#: position survive intact. Verified, and pinned by a test.
#:
#: 2: Palette defaults to the left dock area and Layers to the right (was both
#: right).
#: 3: The Tools, Colours and History docks and the tool-options toolbar were
#: added, and the default arrangement became Tools/Palette/Colours on the left
#: with History above Layers on the right. One bump for the whole set: a saved
#: layout from version 2 knows nothing about any of them, and restoring it
#: would silently swallow all four.
#: 4: The Palette and Colours docks merged into one `ColourDock`, showing
#: whichever panel the open document's pixel kind can use. `PalettePanel` and
#: `ColoursPanel` stopped being separate saveable docks, so a version-3 blob
#: names two objects that no longer exist.
#: 5: The document strip, a third toolbar row under the menu bar, was added.
#: 6: The Tools dock became a three-column icon grid and the Layers dock's
#: stack buttons became icons, so both docks want noticeably less width than
#: the arrangement a version-5 blob restores. Nothing in a version-5 layout
#: is *invalid* here, which is exactly the problem: it would restore cleanly
#: and quietly keep the old wide columns, so anyone who has run the program
#: before would never see the narrower default this change is for. The cost
#: is stated plainly rather than buried: a bump discards **every** existing
#: user's dock arrangement, not only the two docks that changed. Versions 2
#: to 5 each did the same for smaller reasons.
#: 7: The Layers dock's default width went from 7.5 to 13.5 font heights
#: (169px to about 256px) so a 64px layer thumbnail leaves room for the name.
#: A version-6 blob would restore the old narrow column.
#: 8: The Palette Preview dock was added, hidden by default and tabbed with
#: History. A version-7 blob knows nothing of it, so restoring one would leave
#: the new dock wherever Qt put it rather than in History's tab group.
#: 9: The Layers dock's default width went from 13.5 to 14.75 font heights so
#: a layer name keeps 14 characters beside its thumbnail and padlock. A
#: version-8 blob would restore the narrower column.
#: 10: History took a third of the right column by default, Layers the rest,
#: where Qt's own split had given History nearly half. A version-9 blob would
#: restore the old split.
#: 11: The Colour Wheel dock was added, hidden by default and tabbed with
#: Layers. A version-10 blob knows nothing of it, so restoring one would leave
#: the new dock wherever Qt put it rather than in Layers' tab group.
#: 12: The Sprite Check dock (tabbed with History) and the Reference dock
#: (tabbed with Layers) were added, hidden by default. A version-11 blob knows
#: neither, so restoring one would leave them wherever Qt put them.
STATE_VERSION = 12

#: How many recent files Open Recent shows, a preference. The default is long
#: enough to be useful, short enough that the menu stays scannable; 0 turns
#: recording and showing off. The ceiling keeps a flat submenu clear of Qt's
#: scroll arrows on a 1080p screen.
KEY_RECENT_LIMIT = "files/recent_limit"
MIN_RECENT_LIMIT = 0
MAX_RECENT_LIMIT = 30
DEFAULT_RECENT_LIMIT = 10

#: Toolbar button style. "auto" defers to whether an icon set is installed,
#: which is the right default while there is none: the resolution lives at
#: the call site, not here, because this module has no business importing the
#: icon provider.
TOOLBAR_LABEL_MODES = ("auto", "text-only", "text-beside-icon", "icons-only")

#: The window colour theme. Duplicated from `themes.NAMES` deliberately:
#: this module must not import Qt colour handling, the same reason
#: `DEFAULT_SELECTION_SHADE_COLOUR` is a plain hex string rather than a
#: `QColor`, and the duplication is guarded by a test asserting the two
#: stay equal. `"system"` rather than `"auto"`: `"auto"` elsewhere in this
#: module means daubED derives the value itself, whereas "system" means
#: daubED declines to set one and something outside the program decides.
WINDOW_THEMES = (
    "system",
    "light",
    "silver",
    "ash",
    "graphite",
    "dim",
    "dark",
    "charcoal",
    "frost",
    "mist",
    "slate",
    "steel",
    "dark_blue",
    "pale_green",
    "light_green",
    "mid_green",
    "dim_green",
    "dark_green",
    "pale_teal",
    "light_teal",
    "mid_teal",
    "dim_teal",
    "dark_teal",
    "pale_orange",
    "light_orange",
    "mid_orange",
    "dim_orange",
    "dark_orange",
    "pale_rose",
    "light_rose",
    "mid_rose",
    "dim_rose",
    "dark_rose",
    "pale_violet",
    "light_violet",
    "mid_violet",
    "dim_violet",
    "dark_violet",
    "haze",
    "high_contrast_dark",
    "high_contrast_light",
    "solarized_light",
    "solarized_dark",
    "daubed",
)
DEFAULT_WINDOW_THEME = "system"
#: Marks an imported theme, `user:<file stem>`. Repeated from
#: `themes.USER_PREFIX` for the reason above, under the same kind of test.
#: Only the window knows which files exist, so a name of this shape is taken
#: on trust here.
USER_WINDOW_THEME_PREFIX = "user:"

#: The Tools dock's icon sizes, in pixels. Three steps, matching the sizes
#: `icons.RENDERED_SIZES` populates, so every step is drawn rather than
#: scaled. The main toolbar is not covered: it stays at `theme`'s own 16.
TOOL_ICON_SIZES = (16, 24, 32)
#: Medium. 16 stays available for maximum canvas, but the reason for drawing
#: a set at all is that twenty-four tools are tellable apart at a glance, and
#: several of them are not at 16.
DEFAULT_TOOL_ICON_SIZE = 24

KEY_GEOMETRY = "window/geometry"
KEY_STATE = "window/state"
#: The dock height keepers' records, as JSON, bound by digest to the
#: `KEY_STATE` blob written beside them: see `dock_heights`.
KEY_DOCK_HEIGHTS = "window/dock_heights"
KEY_RECENT = "files/recent"
#: Find Command's recently run ids, a JSON list like `KEY_RECENT`.
KEY_RECENT_COMMANDS = "ui/recent_commands"
MAX_RECENT_COMMANDS = 8
KEY_TOOLBAR_LABEL_MODE = "ui/toolbar_label_mode"
KEY_WINDOW_THEME = "ui/window_theme"
KEY_TOOL_ICON_SIZE = "ui/tool_icon_size"
#: Named for what it stores: the default new images come up in, not what the
#: Palette panel shows for the image open right now, which is a per-image
#: override this module never persists.
KEY_DEFAULT_PALETTE_SORT_MODE = "view/default_palette_sort_mode"

#: Per-tool option **defaults**, as JSON: `{tool name: {option name: value}}`,
#: holding only the entries that differ from the tool's own schema default.
#:
#: JSON for the reason the recent list is: the ini backend joins a list with
#: commas and hands a one-element list back as a bare string, and it has no
#: nested type at all. Tool options are exactly the nested case.
#:
#: **Defaults, not current values**, which is the whole difference from the
#: `tools/options` key this replaces. That one stored whatever the toolbar was
#: left showing, written once at close, so "why did my brush open at size 15"
#: had no answer and no control. Every tool now opens at its user default and
#: a toolbar edit lasts the session. Pruning to overrides is
#: `daubed.tools.defaults.prune_to_overrides`'s job and is done by the caller
#: before assigning here: this layer has no business knowing what a default is.
KEY_TOOL_DEFAULTS = "tools/defaults"

#: The combine mode every selection tool starts a session on.
#:
#: **A scalar key, because the value is a scalar**: one class attribute with
#: one home. Threading it through the `{tool: {...}}` blob above would invent a
#: second shape for one option and hand it four per-tool homes, which is the
#: state `SelectionToolBase` keeps it out of the instance dict to prevent.
KEY_DEFAULT_SELECTION_MODE = "tools/default_selection_mode"

#: The tool the window opens on. A name from `TOOL_CLASSES`; anything else
#: degrades to `DEFAULT_STARTUP_TOOL`, the same way `hidpi_mode` degrades.
KEY_STARTUP_TOOL = "tools/startup_tool"

#: Whether the Tools panel offers the optional Pan and Zoom tools. Off by
#: default: middle-drag and the wheel already pan and zoom from any tool.
KEY_SHOW_VIEW_TOOLS = "tools/show_view_tools"

#: How far the large tool-size commands (Ctrl+[ and Ctrl+]) step the active
#: tool's size per press. The plain pair always steps by one.
KEY_TOOL_SIZE_STEP = "tools/size_step"
MIN_TOOL_SIZE_STEP = 1
MAX_TOOL_SIZE_STEP = 100
DEFAULT_TOOL_SIZE_STEP = 5

#: What the Constrain key on a selection or moved-piece resize handle keeps: a value of
#: `tools.frame.SHIFT_ASPECT_OPTION`, whose `default` is the default. Absent
#: unless the user chose otherwise: writers remove it at the default.
KEY_SHIFT_RESIZE_ASPECT = "tools/shift_resize_aspect"

#: The addons the user has agreed to run, as JSON: a list of `[path, digest]`
#: pairs. Both halves, because the digest is what makes a stored agreement
#: about the code that was actually seen rather than about a filename, and the
#: path is what stops the same content confirmed in one place running silently
#: from another.
#:
#: **Storage only. What the pairs mean is the loader's**, which keys on them
#: and asks about anything absent, the same division of labour the tool
#: defaults keep with the pruner.
KEY_ADDON_CONFIRMED = "addons/confirmed"

#: The scripts the user has agreed to run, in the same `[path, digest]` shape
#: and for the same reason. A key of its own: agreeing to run a file as an
#: addon at startup is not agreeing to run it from the Scripts menu.
KEY_SCRIPT_CONFIRMED = "scripts/confirmed"

#: Declared, defaulted, and deliberately without a dialog. See the module
#: docstring.
KEY_KEYBINDS = "input/keybinds"
KEY_KEYBINDS_SECONDARY = "input/keybinds_secondary"
KEY_HIDPI_MODE = "display/hidpi_mode"

#: What plain wheel does over the canvas. One scalar key per modifier slot,
#: the same reason `KEY_NEW_IMAGE_WIDTH`/`HEIGHT` are two keys.
KEY_WHEEL_PLAIN = "input/wheel_plain"
#: What Ctrl+wheel does over the canvas.
KEY_WHEEL_CTRL = "input/wheel_ctrl"
#: What Shift+wheel does over the canvas.
KEY_WHEEL_SHIFT = "input/wheel_shift"
#: What Alt+wheel does over the canvas. A key of its own, so adding the slot
#: left every existing plain, Ctrl and Shift choice where it was.
KEY_WHEEL_ALT = "input/wheel_alt"

#: The canvas's wheel action ids. Duplicated from `canvas_widget` rather than
#: imported, like `WINDOW_THEMES`, and pinned by a test to stay equal.
WHEEL_ACTIONS = ("scroll-vertical", "zoom", "scroll-horizontal", "tool-size")
#: The browser convention: plain wheel scrolls, Ctrl zooms, Shift scrolls
#: across. Alt resizes the tool, as in many paint programs.
DEFAULT_WHEEL_BINDINGS = {
    "plain": "scroll-vertical",
    "ctrl": "zoom",
    "shift": "scroll-horizontal",
    "alt": "tool-size",
}
_WHEEL_KEYS = {
    "plain": KEY_WHEEL_PLAIN,
    "ctrl": KEY_WHEEL_CTRL,
    "shift": KEY_WHEEL_SHIFT,
    "alt": KEY_WHEEL_ALT,
}

#: Which key, held mid-drag, squares a shape or selection, snaps a line's
#: angle and keeps a resize's proportions.
KEY_CONSTRAIN_MODIFIER = "input/constrain_modifier"
#: The keys it can be. Duplicated from `canvas_widget.CONSTRAIN_SLOTS` like
#: `WHEEL_ACTIONS`, and pinned by a test to stay equal.
CONSTRAIN_MODIFIERS = ("shift", "ctrl", "alt")
DEFAULT_CONSTRAIN_MODIFIER = "shift"

#: Which resampling the canvas uses when a zoom step does not land on a
#: device-pixel-exact scale: below 1:1, or at a step in
#: `daubed.render.viewport.FRACTIONAL_STEPS`. Replaces a boolean of the same
#: shape as `hidpi_mode` that never had a reader; this key is read, by
#: `CanvasItem.paint`.
KEY_ZOOM_INTERPOLATION = "view/zoom_interpolation"

#: Whether a size-bearing tool outlines its footprint at the pointer. On by
#: default, since without it a dab's size is invisible until it lands.
KEY_SHOW_BRUSH_OUTLINE = "view/show_brush_outline"

#: Whether the pointer over the canvas carries the active tool's icon. On by
#: default, so the pointer itself says which tool a click will use.
KEY_SHOW_TOOL_ICON_CURSOR = "view/show_tool_icon_cursor"

#: Whether the image-pixel rulers run along the canvas's top and left edges.
#: Off by default. Persisted, unlike Pixel Grid: the grid is a working aid
#: for one zoom, while rulers are a layout choice, like showing the toolbar.
KEY_SHOW_RULERS = "view/show_rulers"

#: Whether the canvas draws every pixel at the shape `KEY_PIXEL_ASPECT`
#: names, as an old game's screen shows it. Off by default; persisted like the
#: rulers, since someone drawing for such a game wants it every day.
KEY_ASPECT_CORRECTED_VIEW = "view/aspect_corrected"

#: The pixel shape the aspect-corrected view draws, height over width as
#: `str(Fraction)` (`"6/5"`, `"3/5"`). Kept while the view is off, so turning
#: it back on shows the same shape. A value `parse_pixel_aspect` refuses reads
#: as the default.
KEY_PIXEL_ASPECT = "view/pixel_aspect"

#: Which numbers the rulers count in, one of `RULER_STEP_MODES` (Decimal's
#: 1, 2, 5, 10 by default). An unknown stored value degrades to the default.
KEY_RULER_STEPS = "view/ruler_steps"

#: Whether View > Tiling shows the copies its mode lays out. On by default;
#: unticked, tiling still wraps, the copies are only hidden. Persisted, so a
#: deliberate hide survives a launch, where the mode itself starts at None.
KEY_SHOW_TILE_COPIES = "view/show_tile_copies"

#: Whether View > Tiling's copies are for viewing only: ticked, painting stays
#: on the image and nothing wraps or repeats. Off by default.
KEY_TILE_NO_OVERPAINT = "view/tile_no_overpaint"

#: Whether an effect dialog's Tiled box (Make Seamless) opens ticked, showing
#: tile copies for the dialog's life. On by default.
KEY_DIALOG_TILE_COPIES = "view/dialog_tile_copies"

#: Whether the tool options strip wraps onto more rows when it does not fit,
#: rather than hiding options behind its overflow button. On by default.
KEY_WRAP_TOOL_OPTIONS = "ui/wrap_tool_options"

#: "auto" reproduces the ladder's original, setting-free behaviour extended to
#: the fractional steps it did not have yet: smooth below 1:1 and at a
#: fractional step, where resampling happens either way or cannot map onto
#: whole device pixels regardless; nearest at every integer step at or above
#: 1:1, which is what keeps sprite work crisp. "nearest" and "smooth" pin one
#: behaviour everywhere, including the integer steps and the below-1:1 range.
ZOOM_INTERPOLATION_MODES = ("nearest", "smooth", "auto")

#: The zoom a `New`, `Open` or `Open Recent` document lands on. "fit" is
#: `CanvasWidget.set_document`'s original, setting-free behaviour: the
#: largest ladder step the image fits at. "actual" seeds `ACTUAL_SIZE_INDEX`
#: instead, so a small sprite does not always open zoomed to fill the window.
KEY_OPEN_ZOOM_MODE = "view/open_zoom_mode"
OPEN_ZOOM_MODES = ("fit", "actual")

#: Whether the status bar's cursor-colour readout shows RGB or HSV. A stored
#: value outside `COLOUR_READOUT_MODES` degrades to the default rather than
#: raising, the same as `hidpi_mode`: a hand-edited ini file must not stop the
#: window building.
KEY_COLOUR_READOUT_MODE = "display/colour_readout_mode"
COLOUR_READOUT_MODES = ("rgb", "hsv")

#: How Levels' Gamma box is numbered: "paintnet" (above 1 darkens) or
#: "photoshop" (above 1 brightens). Only the box changes; stored gamma values
#: are Paint.NET's either way. Reading degrades and writing refuses, as
#: `colour_readout_mode` does.
KEY_LEVELS_GAMMA_NUMBERING = "adjustments/levels_gamma_numbering"
LEVELS_GAMMA_NUMBERINGS = GAMMA_NUMBERINGS

#: The selection wash. Stored and honoured now, with no dialog onto it yet,
#: unlike the three above, which are storage contracts nothing reads. An empty
#: string means "outline only", which is why the off state is not a separate
#: boolean key: two keys that can disagree about whether shading is on is one
#: more state than the feature has.
KEY_SELECTION_SHADE_COLOUR = "view/selection_shade_colour"

#: The document strip's thumbnail side, in pixels. `view/` prefix, matching
#: `KEY_SELECTION_SHADE_COLOUR`: chrome appearance, not a document property.
KEY_DOCUMENT_THUMBNAIL_SIZE = "view/document_thumbnail_size"

#: The Layers panel's thumbnail side, in pixels, with 0 meaning Off.
KEY_LAYER_THUMBNAIL_SIZE = "view/layer_thumbnail_size"

#: Frame View's onion skin: how many frames to ghost each side, how strongly,
#: and whether to tint them and wrap at the ends. The on/off toggle itself is
#: not stored, like the pixel grid's.
KEY_ONION_BEFORE = "view/onion_before"
KEY_ONION_AFTER = "view/onion_after"
KEY_ONION_OPACITY = "view/onion_opacity"
KEY_ONION_TINT = "view/onion_tint"
KEY_ONION_WRAP = "view/onion_wrap"

#: The Palette Preview dock's colormap source, table, row, fade colour, cycle
#: speed and range, as one JSON object. Whether light or cycle is on is not
#: stored, like the pixel grid's toggle.
KEY_PALETTE_PREVIEW = "view/palette_preview"

#: Sprite Check's rule switches, as one JSON object of rule id to bool.
#: Diff-only: `core.sprite_check.prune_switches` drops every entry equal to its
#: rule's default, called by the writer, so a changed default reaches everyone
#: who never touched that rule.
KEY_SPRITE_CHECK_RULES = "view/sprite_check_rules"

#: The Reference panel's image list, the shown entry and its canvas
#: settings, as one JSON object. Per window, not per document.
KEY_REFERENCE = "view/reference"

REFERENCE_PLACEMENTS = ("off", "under", "over")
REFERENCE_SIZE_MODES = ("fit", "actual")
DEFAULT_REFERENCE_OPACITY = 50
#: Offset limit in image pixels, either way: past any document's size.
MAX_REFERENCE_OFFSET = 65535

#: The Tiling Settings dialog's intervals and shift, as one JSON object of
#: `across`, `down` and `shift`. Diff-only: an entry at its default (the
#: image's own size, a shift of 0) is left out, and the key goes when all
#: three are. The tiling mode is not stored, like the mirror toggles.
KEY_TILING_LATTICE = "view/tiling_lattice"

#: Palette cycle speed, in steps per second.
MIN_CYCLE_SPEED = 1
MAX_CYCLE_SPEED = 30
DEFAULT_CYCLE_SPEED = 8


def default_palette_preview() -> dict:
    """The Palette Preview dock's values before anything is stored: the
    computed light table, fading to black, and indices 0 to 15 cycling."""
    return {
        "source": None,
        "table": None,
        "row": 0,
        "fade": [0, 0, 0],
        "speed": DEFAULT_CYCLE_SPEED,
        "first": 0,
        "last": 15,
    }


def default_reference() -> dict:
    """The Reference panel before anything is stored: no images, shown off
    the canvas at half opacity, fitted with no offset."""
    return {
        "paths": [],
        "shown": None,
        "placement": "off",
        "opacity": DEFAULT_REFERENCE_OPACITY,
        "size": "fit",
        "offset_x": 0,
        "offset_y": 0,
    }


def _is_file(path: str) -> bool:
    """`Path.is_file`, but an unreadable directory or an over-long name reads
    as absent rather than raising at startup."""
    try:
        return Path(path).is_file()
    except (OSError, ValueError):
        return False


def _is_window_theme(value) -> bool:
    """A built-in's name or the shape of an imported theme's. `isinstance`
    first: a hand-edited value can come back as a list, which must not raise."""
    return isinstance(value, str) and (
        value in WINDOW_THEMES
        or len(value) > len(USER_WINDOW_THEME_PREFIX)
        and value.startswith(USER_WINDOW_THEME_PREFIX)
    )


def _is_int(value) -> bool:
    """A JSON integer, which excludes a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


#: The fields of one dock height keeper's record, all whole pixels.
DOCK_HEIGHT_FIELDS = ("target", "neighbour_target", "dock", "column")
#: Far past any real screen: a larger value is a hand edit, not a height.
_DOCK_HEIGHT_LIMIT = 100000


def _state_digest(state) -> str:
    return hashlib.sha1(bytes(state)).hexdigest()


def _dock_height_entry(entry) -> dict[str, int] | None:
    """One keeper's record with just its four fields, or None if any is
    missing, not a whole number, out of range, or the record contradicts
    itself (a dock taller than its column)."""
    if not isinstance(entry, dict):
        return None
    values = {}
    for field in DOCK_HEIGHT_FIELDS:
        value = entry.get(field)
        if type(value) is not int or not 0 < value <= _DOCK_HEIGHT_LIMIT:
            return None
        values[field] = value
    if values["dock"] > values["column"]:
        return None
    if values["target"] + values["neighbour_target"] > _DOCK_HEIGHT_LIMIT:
        return None
    return values


def _bounded_whole_number(value, low: int, high: int, default: int) -> int:
    """A stored whole number within `low`..`high`, else `default`. A bool and
    a fraction are the default too: `int()` would quietly read True as 1 and
    2.5 as 2. An ini hands back text, so a padded number still reads."""
    if isinstance(value, bool):
        return default
    if isinstance(value, float):
        if not value.is_integer():
            return default
        value = int(value)
    elif isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            return default
    elif not isinstance(value, int):
        return default
    if not low <= value <= high:
        return default
    return value


#: Whether an indexed file opens as a truecolour document rather than as the
#: indexed one it is on disk. Off by default: preserving the file's own mode is
#: this program's whole premise, so the Paint.NET-style working mode is the
#: thing a user opts into, never the thing they get by surprise.
KEY_OPEN_AS_TRUECOLOUR = "files/open_indexed_as_truecolour"

#: Whether the preference above also covers daubED's own `.daub` documents.
#: Off by default, and separate rather than folded into the one above, because
#: the two files are not the same kind of thing. An imported image has no
#: recorded editing mode, so choosing one for it is the only option; a native
#: document was saved in a mode its author chose, and converting it on open
#: means the first save writes `rgba8` over that, and where the palette has
#: duplicate colours, the way back is a first-match-wins colour lookup, so the
#: file stops storing the indices it stored before. Reading it as an *import*
#: preference is what keeps a native document round-tripping exactly.
KEY_OPEN_NATIVE_AS_TRUECOLOUR = "files/open_indexed_native_as_truecolour"

#: What opening an image tagged with a colour profile other than sRGB does.
#: "keep" (the default) shows its stored numbers as they are, with a warning;
#: "convert" converts a truecolour image's numbers to sRGB as it opens, so it
#: looks as a colour-managed viewer shows it. An indexed image is never
#: converted on open, whichever is set: its palette's numbers are the asset.
KEY_OPEN_TAGGED_PROFILE = "files/open_tagged_profile"
OPEN_TAGGED_PROFILE_MODES = ("keep", "convert")

#: Which palette index a Doom picture's transparent gaps become when it is
#: opened. 247 by default, the index Doom's own palette can spare because it
#: duplicates another colour there; a Heretic, Hexen or custom palette may
#: need a different one kept free. Read at open time, never at save.
KEY_DOOM_PICTURE_TRANSPARENT_INDEX = "files/doom_picture_transparent_index"

#: The size File > New builds a document at. Two int keys rather than one
#: tuple-shaped key, for the same reason KEY_TOOL_DEFAULTS is JSON and not a
#: plain value: the ini backend has no nested/tuple type to round-trip.
KEY_NEW_IMAGE_WIDTH = "files/new_image_width"
KEY_NEW_IMAGE_HEIGHT = "files/new_image_height"

#: Whether File > New fills the background opaque white rather than leaving it
#: transparent. On by default: a blank canvas to draw on is the more common
#: expectation than a transparent one, and transparency is one click away.
KEY_NEW_IMAGE_WHITE_BACKGROUND = "files/new_image_white_background"

#: Whether File > New skips its dialog and reuses the last answer given there.
#: Off by default. Even on, only a truecolour last answer is reused: an
#: indexed image needs a palette chosen, which the last answer does not keep.
KEY_NEW_IMAGE_SKIP_DIALOG = "files/new_image_skip_dialog"

#: Whether the File > New dialog opens on the last answer given there rather
#: than on the size and fill above. Off by default.
KEY_NEW_IMAGE_OPEN_ON_LAST = "files/new_image_open_on_last"

#: The last answer the New dialog was accepted with. **Separate keys from the
#: three above, never written over them**: those are the Preferences seed the
#: dialog opens on, and an answer given in the dialog is per-image. Scalar
#: keys, for the reason `KEY_NEW_IMAGE_WIDTH`/`HEIGHT` are two. No palette:
#: it is a file or an open image, neither of which outlives the session.
KEY_LAST_NEW_IMAGE_WIDTH = "files/last_new_image_width"
KEY_LAST_NEW_IMAGE_HEIGHT = "files/last_new_image_height"
KEY_LAST_NEW_IMAGE_WHITE_BACKGROUND = "files/last_new_image_white_background"
KEY_LAST_NEW_IMAGE_INDEXED = "files/last_new_image_indexed"

#: The grid the sprite sheet dialog was last accepted with. Diff-only: a field
#: back at its default removes its keys, so a later build changing a default
#: still reaches this user. Scalar keys, two per pair, for the reason
#: `KEY_NEW_IMAGE_WIDTH`/`HEIGHT` are two. No cell default here: it is a square
#: of the sheet's shorter side, which only the dialog knows.
KEY_SLICER_MODE = "slicer/mode"
KEY_SLICER_CELL_WIDTH = "slicer/cell_width"
KEY_SLICER_CELL_HEIGHT = "slicer/cell_height"
KEY_SLICER_COLUMNS = "slicer/columns"
KEY_SLICER_ROWS = "slicer/rows"
KEY_SLICER_MARGIN_X = "slicer/margin_x"
KEY_SLICER_MARGIN_Y = "slicer/margin_y"
KEY_SLICER_SPACING_X = "slicer/spacing_x"
KEY_SLICER_SPACING_Y = "slicer/spacing_y"
KEY_SLICER_SKIP_EMPTY = "slicer/skip_empty"
KEY_SLICER_MERGE = "slicer/merge"
KEY_SLICER_ALIGN = "slicer/align"
DEFAULT_SLICER_COUNT = (1, 1)
DEFAULT_SLICER_MARGIN = (0, 0)
DEFAULT_SLICER_SPACING = (0, 0)
DEFAULT_SLICER_SKIP_EMPTY = True
#: Detection's merge distance: its default and the spin box's top.
DEFAULT_SLICER_MERGE = 2
MAX_SLICER_MERGE = 64
#: `core.sheet.Align` values, spelled out so this module stays clear of core.
SLICER_ALIGNS = ("bottom", "centre", "top_left")
DEFAULT_SLICER_ALIGN = "bottom"

#: Save Batch As's remembered fields, diff-only like the slicer's. The format
#: is a writable format's first extension, or "" for "Same as each image".
KEY_BATCH_SAVE_PATTERN = "batch_save/pattern"
KEY_BATCH_SAVE_NUMBER_START = "batch_save/number_start"
KEY_BATCH_SAVE_LETTER_START = "batch_save/letter_start"
KEY_BATCH_SAVE_FORMAT = "batch_save/format"
DEFAULT_BATCH_SAVE_PATTERN = "{name}_{n:2}"
DEFAULT_BATCH_SAVE_NUMBER_START = 1
MAX_BATCH_SAVE_NUMBER_START = 99999
DEFAULT_BATCH_SAVE_LETTER_START = "A"

#: The margin and spacing Pack into Sheet was last accepted with, diff-only
#: like the slicer's. Columns are not kept: they depend on the frame count.
KEY_PACKER_MARGIN_X = "packer/margin_x"
KEY_PACKER_MARGIN_Y = "packer/margin_y"
KEY_PACKER_SPACING_X = "packer/spacing_x"
KEY_PACKER_SPACING_Y = "packer/spacing_y"
DEFAULT_PACKER_MARGIN = (0, 0)
DEFAULT_PACKER_SPACING = (0, 0)

#: The Make Brightmap dialog's last accepted answer, stored as a JSON diff.
KEY_BRIGHTMAP_ANSWER = "brightmap/answer"

#: Whether an action that would throw unsaved work away asks first. On by
#: default. Off, a floating piece is still committed rather than cancelled
#: before the document goes, its history with it.
KEY_CONFIRM_DISCARD = "files/confirm_discard"

#: Whether opening a file that is already open switches to the open copy
#: rather than opening a second, independent one. Off by default, which is the
#: upgrade-safe direction: off is the program's existing behaviour, so nobody's
#: open changes under them, and blocking repeat opens is the thing a user opts
#: into rather than the thing they get by surprise.
KEY_REOPEN_ACTIVATES_EXISTING = "files/reopen_activates_existing"

#: Named document groups, as JSON: a list of `{name, paths, collapsed}`
#: dicts, `daubed.core.document_groups.DocumentGroups.to_json_ready`'s own
#: shape. JSON for the same reason `KEY_RECENT` and `KEY_TOOL_DEFAULTS` are:
#: the ini backend has no nested type, and a group's path list is exactly
#: that. Never a `DocumentGroups` object at this layer: `core/` stays
#: unimportable-by-nothing-in-particular and this module has no business
#: knowing what a group *does*, only what one round-trips as.
KEY_DOCUMENT_GROUPS = "files/groups"

DEFAULT_ZOOM_INTERPOLATION = "auto"
DEFAULT_SHOW_BRUSH_OUTLINE = True
DEFAULT_SHOW_TOOL_ICON_CURSOR = True
DEFAULT_SHOW_RULERS = False
DEFAULT_ASPECT_CORRECTED_VIEW = False
DEFAULT_PIXEL_ASPECT = str(PIXEL_ASPECT_TALL)
DEFAULT_RULER_STEPS = "decimal"
DEFAULT_SHOW_TILE_COPIES = True
DEFAULT_TILE_NO_OVERPAINT = False
DEFAULT_DIALOG_TILE_COPIES = True
DEFAULT_WRAP_TOOL_OPTIONS = True
DEFAULT_OPEN_ZOOM_MODE = "fit"
DEFAULT_OPEN_AS_TRUECOLOUR = False
DEFAULT_OPEN_NATIVE_AS_TRUECOLOUR = False
DEFAULT_OPEN_TAGGED_PROFILE = "keep"
#: Taken from the codec rather than restated, so the preference's default and
#: the decoder's own cannot drift apart.
DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX = DEFAULT_TRANSPARENT_INDEX
DEFAULT_HIDPI_MODE = "auto"
#: RGB rather than HSV: it is the form the palette and colour panels already
#: show, so the readout agrees with the rest of the program by default.
DEFAULT_COLOUR_READOUT_MODE = "rgb"
#: Paint.NET's, the numbering the stored values already use.
DEFAULT_LEVELS_GAMMA_NUMBERING = "paintnet"
#: 800x600: a conventional general-purpose default, distinct from the
#: sprite-typical sizes this program otherwise favours.
DEFAULT_NEW_IMAGE_WIDTH = 800
DEFAULT_NEW_IMAGE_HEIGHT = 600
DEFAULT_NEW_IMAGE_WHITE_BACKGROUND = True
DEFAULT_NEW_IMAGE_SKIP_DIALOG = False
DEFAULT_NEW_IMAGE_OPEN_ON_LAST = False
DEFAULT_CONFIRM_DISCARD = True
DEFAULT_REOPEN_ACTIVATES_EXISTING = False
#: The tool daubED has always opened on, now stated rather than hardcoded at
#: the call site.
DEFAULT_STARTUP_TOOL = "pencil"
DEFAULT_SHOW_VIEW_TOOLS = False

#: Neutral white, matching `canvas_widget.SELECTION_SHADE_COLOUR`. Named here
#: as a string because the settings layer must not import Qt colour handling
#: for a preference it only stores.
DEFAULT_SELECTION_SHADE_COLOUR = "#ffffff"

#: Matching `document_strip.DEFAULT_THUMBNAIL_BOX`/`MIN_`/`MAX_THUMBNAIL_BOX`.
#: Duplicated rather than imported, the same reason
#: `DEFAULT_SELECTION_SHADE_COLOUR` is not imported from `canvas_widget`: this
#: module has no business importing a QToolBar subclass for three integers.
DEFAULT_DOCUMENT_THUMBNAIL_SIZE = 48
MIN_DOCUMENT_THUMBNAIL_SIZE = 32
MAX_DOCUMENT_THUMBNAIL_SIZE = 128

#: Matching `layers_panel.DEFAULT_`/`MIN_`/`MAX_THUMBNAIL_BOX`, duplicated for
#: the same reason as the strip's three. 0 is accepted as well, meaning Off.
DEFAULT_LAYER_THUMBNAIL_SIZE = 64
MIN_LAYER_THUMBNAIL_SIZE = 16
MAX_LAYER_THUMBNAIL_SIZE = 64
LAYER_THUMBNAILS_OFF = 0

#: Frames ghosted on each side of the shown one. Matching
#: `render/frame_view.OnionSkin`'s defaults, duplicated for the reason above.
DEFAULT_ONION_COUNT = 1
MIN_ONION_COUNT = 0
MAX_ONION_COUNT = 5
#: The nearest ghost's opacity, in percent.
DEFAULT_ONION_OPACITY = 35
MIN_ONION_OPACITY = 5
MAX_ONION_OPACITY = 90
DEFAULT_ONION_TINT = True
DEFAULT_ONION_WRAP = False

#: The primary and secondary colours a session starts with, and what the
#: Colours panel's Reset button puts them back to. Matches
#: `colours_panel.DEFAULT_PRIMARY`/`DEFAULT_SECONDARY`, black and white,
#: opaque, stored as a string for the same reason
#: `DEFAULT_SELECTION_SHADE_COLOUR` is: this module has no business knowing
#: what a colour is, only what one round-trips as.
KEY_DEFAULT_PRIMARY_COLOUR = "colours/default_primary"
KEY_DEFAULT_SECONDARY_COLOUR = "colours/default_secondary"
DEFAULT_DEFAULT_PRIMARY_COLOUR = "#000000"
DEFAULT_DEFAULT_SECONDARY_COLOUR = "#ffffff"

#: The favourites strip, as a JSON list of `#rrggbbaa` strings. JSON for the
#: reason `KEY_DOCUMENT_GROUPS` gives; never a `FavouriteColours` at this layer.
KEY_FAVOURITE_COLOURS = "colours/favourites"

#: Whether a launch shows the stored favourites or the starter set. Off only
#: changes what a launch shows: edits still save, so turning it back on brings
#: the last collection back rather than losing it.
KEY_KEEP_FAVOURITES = "colours/keep_favourites"
DEFAULT_KEEP_FAVOURITES = True

#: How many swatch rows the favourites strip asks for before it scrolls. A
#: preferred height only: a cramped dock may show fewer.
KEY_FAVOURITE_ROWS = "colours/favourite_rows"
MIN_FAVOURITE_ROWS = 1
MAX_FAVOURITE_ROWS = 8
DEFAULT_FAVOURITE_ROWS = 2

#: Swatches per row of the favourites strip, the swatch edge following the
#: dock's width so a slot keeps its row and column. 0 is Auto: a fixed edge
#: from the font, and as many columns as the width holds.
KEY_FAVOURITE_COLUMNS = "colours/favourite_columns"
MIN_FAVOURITE_COLUMNS = 0
MAX_FAVOURITE_COLUMNS = 32
DEFAULT_FAVOURITE_COLUMNS = 16
FAVOURITE_COLUMNS_AUTO = 0


def _is_storable_option(value) -> bool:
    """Whether a tool option value is one this layer round-trips.

    A whole number, a choice string, or a flag. `bool` used to be excluded
    here because it is a subclass of `int` that would come back as 0 or 1
    having gone in as a flag. That reason belonged to the ini-direct
    `tools/options` key this layer replaced: `KEY_TOOL_DEFAULTS` is JSON
    inside one string, where `True` is written `true` and comes back a real
    `bool`, so the flag survives and the exclusion no longer applies.

    **Or a colour: four whole numbers**, a tuple on the way in and a JSON
    list on the way back. This layer keeps the list as it reads it; the
    option's own `clamp` makes it the tuple a tool holds, the same division
    of labour every other value here gets.
    """
    if isinstance(value, (list, tuple)):
        return len(value) == 4 and all(
            isinstance(part, int) and not isinstance(part, bool) for part in value
        )
    return isinstance(value, (bool, int, float, str))


def _stored_option_value(value) -> bool | int | str | list[int]:
    """The value as it is stored: flags kept, numbers narrowed, strings kept,
    a colour as a list of its four numbers.

    **The `bool` branch comes first and the order is the whole point**: `bool`
    is a subclass of `int`, so reaching the `int()` narrowing would turn a
    flag into 0 or 1, which JSON then stores as a number a later run reads
    back as one.
    """
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [int(part) for part in value]
    return int(value)


def _combine_option():
    """The shared selection-mode option, for its choices and its `clamp`.

    Imported on use rather than at module scope: `daubed.tools` pulls in every
    tool module and numpy behind them, and this file is imported by `app.py`
    before any of that is needed. Nothing in `daubed.tools` imports `daubed.ui`,
    so the direction is safe: this is about weight, not about a cycle.
    """
    from daubed.tools.defaults import shared_options
    from daubed.tools.select import COMBINE_OPTION

    for option in shared_options():
        if option.name == COMBINE_OPTION:
            return option
    # **Not a contradiction of "nothing here raises on a broken config".** That
    # rule is about the stored file, which this still degrades rather than
    # refuses. Reaching here means the *build* no longer declares an option
    # this module names, which no config can cause and no default can paper
    # over, so it is a programming error, and a silent fallback would hide it.
    raise LookupError(f"no shared option named {COMBINE_OPTION!r}")


@dataclass(frozen=True)
class NewImageAnswer:
    """What the New dialog was last accepted with: everything but the palette."""

    size: tuple[int, int]
    white_background: bool
    indexed: bool


class SlicerMode(str, Enum):
    """How the sprite sheet dialog cuts. By cell size is the default and is
    never stored; an unknown stored value reads as it."""

    SIZE = "size"
    COUNT = "count"
    DETECT = "detect"


@dataclass(frozen=True)
class SlicerGrid:
    """The sprite sheet dialog's fields. `cell` None means the dialog's own
    default, a square of the sheet's shorter side."""

    mode: SlicerMode = SlicerMode.SIZE
    cell: tuple[int, int] | None = None
    count: tuple[int, int] = DEFAULT_SLICER_COUNT
    margin: tuple[int, int] = DEFAULT_SLICER_MARGIN
    spacing: tuple[int, int] = DEFAULT_SLICER_SPACING
    skip_empty: bool = DEFAULT_SLICER_SKIP_EMPTY
    merge: int = DEFAULT_SLICER_MERGE
    align: str = DEFAULT_SLICER_ALIGN


@dataclass(frozen=True)
class PackerLayout:
    """The Pack into Sheet dialog's remembered fields."""

    margin: tuple[int, int] = DEFAULT_PACKER_MARGIN
    spacing: tuple[int, int] = DEFAULT_PACKER_SPACING


@dataclass(frozen=True)
class BatchSaveFields:
    """Save Batch As's remembered fields. The folder is not one of them."""

    pattern: str = DEFAULT_BATCH_SAVE_PATTERN
    number_start: int = DEFAULT_BATCH_SAVE_NUMBER_START
    letter_start: str = DEFAULT_BATCH_SAVE_LETTER_START
    format: str = ""


@dataclass(frozen=True)
class TilingLattice:
    """The Tiling Settings dialog's fields. An interval of None is the
    image's own extent on that axis, and a count of None unlimited, each
    `Symmetry`'s meaning."""

    across: int | None = None
    down: int | None = None
    shift: int = 0
    count_across: int | None = None
    count_down: int | None = None


class WindowSettings:
    """A typed view onto a QSettings, with defaults that always work."""

    def __init__(self, backend: QSettings) -> None:
        self._settings = backend

    @classmethod
    def for_app(cls) -> WindowSettings:
        """The real user config, in the platform's standard location.

        `app.py` already sets the organization and application names, so the
        default constructor resolves without further wiring. This is the only
        place in the program that constructs a QSettings.
        """
        return cls(QSettings())

    @property
    def backend(self) -> QSettings:
        return self._settings

    @property
    def file_name(self) -> str:
        return self._settings.fileName()

    # ------------------------------------------------------------------
    # Window layout
    # ------------------------------------------------------------------

    def save_window(self, window, dock_heights: dict | None = None) -> bool:
        """Store geometry and dock/toolbar layout. Returns whether it stuck.

        `dock_heights` is the height keepers' records, by dock object name;
        `None` or empty removes any stored one.

        `sync()` is called explicitly rather than left to the destructor. Tests
        close a window and drop it without spinning an event loop, so a
        destructor flush never runs: a test relying on one would pass for the
        wrong reason, and a user quitting the program would lose the layout it
        appeared to save.
        """
        self._settings.setValue(KEY_GEOMETRY, window.saveGeometry())
        state = window.saveState(STATE_VERSION)
        self._settings.setValue(KEY_STATE, state)
        if dock_heights:
            record = {"state": _state_digest(state), "docks": dock_heights}
            self._settings.setValue(KEY_DOCK_HEIGHTS, json.dumps(record))
        else:
            self._settings.remove(KEY_DOCK_HEIGHTS)
        return self.flush()

    def dock_heights(self) -> dict[str, dict[str, int]]:
        """The height keepers' records saved with the stored layout blob, by
        dock object name, or `{}`.

        **Only while that blob is the one they were written with**, checked by
        digest: a build that predates the records rewrites the blob and leaves
        them behind, and seeding those over the split it saved would undo a
        split the user set. A blob from another `STATE_VERSION` fails the same
        way, since the blob embeds its version.

        A hand-edited value of any other shape reads as `{}`, and an entry with
        a missing, non-integer, out of range or self-contradicting field is
        dropped, rather than raising at startup over a config file.
        """
        raw = self._settings.value(KEY_DOCK_HEIGHTS)
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            record = json.loads(raw)
        except (ValueError, RecursionError):
            return {}
        if not isinstance(record, dict):
            return {}
        digest = record.get("state")
        state = self._byte_array(KEY_STATE)
        if not isinstance(digest, str) or state is None or digest != _state_digest(state):
            return {}
        docks = record.get("docks")
        if not isinstance(docks, dict):
            return {}
        entries = {}
        for name, entry in docks.items():
            entry = _dock_height_entry(entry)
            if entry is not None:
                entries[name] = entry
        return entries

    def restore_window(self, window) -> bool:
        """Reapply a saved layout. Returns whether anything was applied.

        **Call this only once every dock and toolbar exists.** `restoreState`
        matches saved entries against the window's children by object name, so
        running it early silently restores nothing at all.
        """
        geometry = self.restore_geometry(window)
        state = self.restore_state(window)
        return geometry or state

    def restore_geometry(self, window) -> bool:
        """Reapply the saved window geometry. Returns whether it was applied."""
        geometry = self._byte_array(KEY_GEOMETRY)
        return geometry is not None and bool(window.restoreGeometry(geometry))

    def restore_state(self, window) -> bool:
        """Reapply the saved dock and toolbar layout. Returns whether it was
        applied; `restore_window`'s ordering rule holds here too."""
        state = self._byte_array(KEY_STATE)
        return state is not None and bool(window.restoreState(state, STATE_VERSION))

    def _byte_array(self, key: str) -> QByteArray | None:
        """A stored blob, or None if it is absent or not a blob.

        An ini edited by hand, or written by a different Qt build, can put a
        plain string where a QByteArray belongs. Handing that to
        `restoreGeometry` raises a TypeError from inside the C++ binding, which
        would take the window down over a config file.
        """
        value = self._settings.value(key)
        if value is None:
            return None
        if isinstance(value, QByteArray):
            return value
        if isinstance(value, (bytes, bytearray)):
            return QByteArray(bytes(value))
        return None

    def flush(self) -> bool:
        """Write through, and report whether the store is actually usable.

        A read-only config directory is a real case (a locked-down account, a
        full disk, a container), and it must degrade to "your layout was not
        saved" rather than to a traceback.
        """
        self._settings.sync()
        return self._settings.status() == QSettings.NoError

    # ------------------------------------------------------------------
    # Recent files
    # ------------------------------------------------------------------

    def recent_files(self) -> list[Path]:
        """Most recent first, with files that no longer exist dropped.

        Pruned on read rather than on write: a file can be deleted or unmounted
        while the program is running, and an entry that opens a dialog saying
        "no such file" is worse than no entry.

        Capped at `recent_limit`, while the store keeps up to
        `MAX_RECENT_LIMIT`: raising the count again gives back the entries in
        between, and a vanished file lets the next stored one move up. Stops
        at the cap so a menu open costs at most that many `exists()` calls,
        each of which can hang on a dropped network share.
        """
        limit = self.recent_limit
        found: list[Path] = []
        if limit == 0:
            return found
        for path in self._stored_recent():
            if path.exists():
                found.append(path)
                if len(found) == limit:
                    break
        return found

    def has_stored_recent(self) -> bool:
        """Whether anything is stored, shown or not (hidden at limit 0, or
        missing on disk): what Clear Recent Files would remove."""
        return bool(self._stored_recent())

    def _stored_recent(self) -> list[Path]:
        """Every stored entry, including ones that no longer exist.

        Stored as a JSON string rather than as a QSettings string list on
        purpose: the ini backend joins a list with commas, so a path containing
        one round-trips as two entries, and a single-entry list comes back as a
        bare string rather than a list of one.
        """
        raw = self._settings.value(KEY_RECENT)
        if not isinstance(raw, str) or not raw:
            return []
        try:
            entries = json.loads(raw)
        except (ValueError, RecursionError):
            return []
        if not isinstance(entries, list):
            return []
        return [Path(entry) for entry in entries if isinstance(entry, str)]

    def note_recent(self, path) -> None:
        """Record a just-opened file at the head of the list. At limit 0
        nothing is recorded and the stored list is left alone: clearing it is
        Clear Recent Files' job, not a spin box tick's."""
        if self.recent_limit == 0:
            return
        path = Path(path).resolve()
        entries = [entry for entry in self._stored_recent() if entry != path]
        entries.insert(0, path)
        self._settings.setValue(
            KEY_RECENT,
            json.dumps([str(entry) for entry in entries[:MAX_RECENT_LIMIT]]),
        )

    @property
    def recent_limit(self) -> int:
        """How many recent files Open Recent shows. Read as `tool_size_step`
        is: anything else is the default."""
        return _bounded_whole_number(
            self._settings.value(KEY_RECENT_LIMIT, DEFAULT_RECENT_LIMIT),
            MIN_RECENT_LIMIT,
            MAX_RECENT_LIMIT,
            DEFAULT_RECENT_LIMIT,
        )

    @recent_limit.setter
    def recent_limit(self, limit: int) -> None:
        limit = max(MIN_RECENT_LIMIT, min(MAX_RECENT_LIMIT, int(limit)))
        self._settings.setValue(KEY_RECENT_LIMIT, limit)

    def clear_recent(self) -> None:
        self._settings.setValue(KEY_RECENT, json.dumps([]))

    def recent_commands(self) -> list[str]:
        """Command ids last run from Find Command, most recent first.

        An id this session has no command for is kept, like a key binding for
        an addon not loaded today: the caller skips it on display.
        """
        raw = self._settings.value(KEY_RECENT_COMMANDS)
        if not isinstance(raw, str) or not raw:
            return []
        try:
            entries = json.loads(raw)
        except (ValueError, RecursionError):
            return []
        if not isinstance(entries, list):
            return []
        return [entry for entry in entries if isinstance(entry, str)][:MAX_RECENT_COMMANDS]

    def note_recent_command(self, command_id: str) -> None:
        """Move `command_id` to the head of the list, capped."""
        entries = [entry for entry in self.recent_commands() if entry != command_id]
        entries.insert(0, command_id)
        self._settings.setValue(
            KEY_RECENT_COMMANDS, json.dumps(entries[:MAX_RECENT_COMMANDS])
        )

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------

    @property
    def toolbar_label_mode(self) -> str:
        value = self._settings.value(KEY_TOOLBAR_LABEL_MODE, "auto")
        return value if value in TOOLBAR_LABEL_MODES else "auto"

    @toolbar_label_mode.setter
    def toolbar_label_mode(self, mode: str) -> None:
        if mode not in TOOLBAR_LABEL_MODES:
            raise ValueError(
                f"{mode!r} is not a toolbar label mode; expected one of "
                f"{', '.join(TOOLBAR_LABEL_MODES)}"
            )
        self._settings.setValue(KEY_TOOLBAR_LABEL_MODE, mode)

    @property
    def window_theme(self) -> str:
        value = self._settings.value(KEY_WINDOW_THEME, DEFAULT_WINDOW_THEME)
        return value if _is_window_theme(value) else DEFAULT_WINDOW_THEME

    @window_theme.setter
    def window_theme(self, name: str) -> None:
        if not _is_window_theme(name):
            raise ValueError(
                f"{name!r} is not a window theme; expected one of "
                f"{', '.join(WINDOW_THEMES)}"
            )
        self._settings.setValue(KEY_WINDOW_THEME, name)

    @property
    def tool_icon_size(self) -> int:
        """The Tools dock's icon size, falling back to the default.

        **Clamps rather than raising**, unlike the setter. A stored value
        comes off disk and may have been hand-edited or written by an older
        build, and refusing to start over it is the wrong trade; a value
        passed in code is a programming error and says so.

        `QSettings` hands an ini-backed integer back as a string, so this
        converts before comparing: a `"24"` that never matched any member of
        `TOOL_ICON_SIZES` would silently pin every restart to the default.
        """
        raw = self._settings.value(KEY_TOOL_ICON_SIZE, DEFAULT_TOOL_ICON_SIZE)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return DEFAULT_TOOL_ICON_SIZE
        return value if value in TOOL_ICON_SIZES else DEFAULT_TOOL_ICON_SIZE

    @tool_icon_size.setter
    def tool_icon_size(self, size: int) -> None:
        if size not in TOOL_ICON_SIZES:
            raise ValueError(
                f"{size!r} is not a tool icon size; expected one of "
                f"{', '.join(str(step) for step in TOOL_ICON_SIZES)}"
            )
        self._settings.setValue(KEY_TOOL_ICON_SIZE, size)

    @property
    def default_palette_sort_mode(self) -> str:
        value = self._settings.value(KEY_DEFAULT_PALETTE_SORT_MODE, DEFAULT_SORT_MODE)
        return value if value in SORT_MODES else DEFAULT_SORT_MODE

    @default_palette_sort_mode.setter
    def default_palette_sort_mode(self, mode: str) -> None:
        if mode not in SORT_MODES:
            raise ValueError(
                f"{mode!r} is not a palette sort mode; expected one of "
                f"{', '.join(SORT_MODES)}"
            )
        self._settings.setValue(KEY_DEFAULT_PALETTE_SORT_MODE, mode)

    @property
    def zoom_interpolation(self) -> str:
        value = self._settings.value(
            KEY_ZOOM_INTERPOLATION, DEFAULT_ZOOM_INTERPOLATION
        )
        if value in ZOOM_INTERPOLATION_MODES:
            return value
        return DEFAULT_ZOOM_INTERPOLATION

    @zoom_interpolation.setter
    def zoom_interpolation(self, mode: str) -> None:
        if mode not in ZOOM_INTERPOLATION_MODES:
            raise ValueError(
                f"unknown zoom interpolation mode {mode!r}; expected one of "
                f"{', '.join(ZOOM_INTERPOLATION_MODES)}"
            )
        self._settings.setValue(KEY_ZOOM_INTERPOLATION, mode)

    @property
    def wheel_bindings(self) -> dict[str, str]:
        """The wheel action per modifier slot, each slot degrading to its own
        default independently, so one unreadable key cannot reset the others."""
        bindings = {}
        for slot, default in DEFAULT_WHEEL_BINDINGS.items():
            value = self._settings.value(_WHEEL_KEYS[slot], default)
            bindings[slot] = value if value in WHEEL_ACTIONS else default
        return bindings

    def set_wheel_binding(self, slot: str, action: str) -> None:
        key = self._wheel_key(slot)
        if action not in WHEEL_ACTIONS:
            raise ValueError(
                f"unknown wheel action {action!r}; expected one of "
                f"{', '.join(WHEEL_ACTIONS)}"
            )
        self._settings.setValue(key, action)

    def clear_wheel_binding(self, slot: str) -> None:
        # Removes rather than writes the default: the store holds only overrides,
        # so a later build changing a default still reaches this user.
        self._settings.remove(self._wheel_key(slot))

    @property
    def constrain_modifier(self) -> str:
        """The Constrain key's name, or the default for a missing or unknown value."""
        value = self._settings.value(KEY_CONSTRAIN_MODIFIER, DEFAULT_CONSTRAIN_MODIFIER)
        return value if value in CONSTRAIN_MODIFIERS else DEFAULT_CONSTRAIN_MODIFIER

    def set_constrain_modifier(self, name: str) -> None:
        if name not in CONSTRAIN_MODIFIERS:
            raise ValueError(
                f"unknown constrain key {name!r}; expected one of "
                f"{', '.join(CONSTRAIN_MODIFIERS)}"
            )
        self._settings.setValue(KEY_CONSTRAIN_MODIFIER, name)

    def clear_constrain_modifier(self) -> None:
        # Removes rather than writes the default, as `clear_wheel_binding` does.
        self._settings.remove(KEY_CONSTRAIN_MODIFIER)

    @staticmethod
    def _wheel_key(slot: str) -> str:
        if slot not in _WHEEL_KEYS:
            raise ValueError(
                f"unknown wheel slot {slot!r}; expected one of "
                f"{', '.join(_WHEEL_KEYS)}"
            )
        return _WHEEL_KEYS[slot]

    @property
    def show_brush_outline(self) -> bool:
        """Whether size-bearing tools outline their footprint at the pointer.

        Through `_bool` for the reason `confirm_discard` gives: the ini
        backend reads a stored False back as the truthy string "false".
        """
        return self._bool(KEY_SHOW_BRUSH_OUTLINE, DEFAULT_SHOW_BRUSH_OUTLINE)

    @show_brush_outline.setter
    def show_brush_outline(self, enabled: bool) -> None:
        self._settings.setValue(KEY_SHOW_BRUSH_OUTLINE, bool(enabled))

    @property
    def show_tool_icon_cursor(self) -> bool:
        """Whether the canvas pointer carries the active tool's icon. Through
        `_bool` for `show_brush_outline`'s reason."""
        return self._bool(KEY_SHOW_TOOL_ICON_CURSOR, DEFAULT_SHOW_TOOL_ICON_CURSOR)

    @show_tool_icon_cursor.setter
    def show_tool_icon_cursor(self, enabled: bool) -> None:
        self._settings.setValue(KEY_SHOW_TOOL_ICON_CURSOR, bool(enabled))

    @property
    def show_rulers(self) -> bool:
        """Whether the canvas rulers are shown. Through `_bool` for
        `show_brush_outline`'s reason."""
        return self._bool(KEY_SHOW_RULERS, DEFAULT_SHOW_RULERS)

    @show_rulers.setter
    def show_rulers(self, enabled: bool) -> None:
        self._settings.setValue(KEY_SHOW_RULERS, bool(enabled))

    @property
    def aspect_corrected_view(self) -> bool:
        """Whether the canvas draws pixels at `pixel_aspect`'s shape.
        Through `_bool` for `show_brush_outline`'s reason."""
        return self._bool(KEY_ASPECT_CORRECTED_VIEW, DEFAULT_ASPECT_CORRECTED_VIEW)

    @aspect_corrected_view.setter
    def aspect_corrected_view(self, enabled: bool) -> None:
        self._settings.setValue(KEY_ASPECT_CORRECTED_VIEW, bool(enabled))

    @property
    def pixel_aspect(self) -> str:
        """The aspect-corrected view's pixel shape, height over width as
        `str(Fraction)`. Anything `parse_pixel_aspect` refuses reads as the
        default, so a hand-edited `"6/0"` cannot stop the window opening."""
        value = self._settings.value(KEY_PIXEL_ASPECT, DEFAULT_PIXEL_ASPECT)
        parsed = parse_pixel_aspect(value) if isinstance(value, str) else None
        # Canonical text, so an exported "12/10" imports again as what it stores.
        return DEFAULT_PIXEL_ASPECT if parsed is None else str(parsed)

    @pixel_aspect.setter
    def pixel_aspect(self, value: str) -> None:
        parsed = parse_pixel_aspect(value) if isinstance(value, str) else None
        if parsed is None:
            raise ValueError(f"not a pixel aspect the view can show: {value!r}")
        text = str(parsed)
        if text == DEFAULT_PIXEL_ASPECT:
            self._settings.remove(KEY_PIXEL_ASPECT)
        else:
            self._settings.setValue(KEY_PIXEL_ASPECT, text)

    @property
    def pixel_aspect_fraction(self) -> Fraction:
        """`pixel_aspect`, parsed."""
        parsed = parse_pixel_aspect(self.pixel_aspect)
        assert parsed is not None  # The getter only returns values that parse.
        return parsed

    @property
    def ruler_steps(self) -> str:
        value = self._settings.value(KEY_RULER_STEPS, DEFAULT_RULER_STEPS)
        if isinstance(value, str) and value in RULER_STEP_MODES:
            return value
        return DEFAULT_RULER_STEPS

    @ruler_steps.setter
    def ruler_steps(self, mode: str) -> None:
        if mode not in RULER_STEP_MODES:
            raise ValueError(
                f"unknown ruler steps {mode!r}; expected one of "
                f"{', '.join(RULER_STEP_MODES)}"
            )
        self._settings.setValue(KEY_RULER_STEPS, mode)

    @property
    def show_tile_copies(self) -> bool:
        """Whether the tiling mode's copies show. Through `_bool` for
        `show_brush_outline`'s reason."""
        return self._bool(KEY_SHOW_TILE_COPIES, DEFAULT_SHOW_TILE_COPIES)

    @show_tile_copies.setter
    def show_tile_copies(self, enabled: bool) -> None:
        self._set_bool_diff(KEY_SHOW_TILE_COPIES, enabled, DEFAULT_SHOW_TILE_COPIES)

    @property
    def tile_no_overpaint(self) -> bool:
        """Whether tile copies are view-only. Through `_bool` for
        `show_brush_outline`'s reason."""
        return self._bool(KEY_TILE_NO_OVERPAINT, DEFAULT_TILE_NO_OVERPAINT)

    @tile_no_overpaint.setter
    def tile_no_overpaint(self, enabled: bool) -> None:
        self._set_bool_diff(KEY_TILE_NO_OVERPAINT, enabled, DEFAULT_TILE_NO_OVERPAINT)

    @property
    def dialog_tile_copies(self) -> bool:
        """Whether an effect dialog's Tiled box opens ticked."""
        return self._bool(KEY_DIALOG_TILE_COPIES, DEFAULT_DIALOG_TILE_COPIES)

    @dialog_tile_copies.setter
    def dialog_tile_copies(self, enabled: bool) -> None:
        self._set_bool_diff(KEY_DIALOG_TILE_COPIES, enabled, DEFAULT_DIALOG_TILE_COPIES)

    def _set_bool_diff(self, key: str, enabled: bool, default: bool) -> None:
        """Store `enabled` only where it differs from `default`, so a later
        build changing the default reaches everyone who never changed it."""
        if bool(enabled) == default:
            self._settings.remove(key)
        else:
            self._settings.setValue(key, bool(enabled))

    @property
    def wrap_tool_options(self) -> bool:
        """Whether the tool options strip wraps. Through `_bool` for
        `show_brush_outline`'s reason."""
        return self._bool(KEY_WRAP_TOOL_OPTIONS, DEFAULT_WRAP_TOOL_OPTIONS)

    @wrap_tool_options.setter
    def wrap_tool_options(self, enabled: bool) -> None:
        self._settings.setValue(KEY_WRAP_TOOL_OPTIONS, bool(enabled))

    @property
    def open_zoom_mode(self) -> str:
        value = self._settings.value(KEY_OPEN_ZOOM_MODE, DEFAULT_OPEN_ZOOM_MODE)
        if value in OPEN_ZOOM_MODES:
            return value
        return DEFAULT_OPEN_ZOOM_MODE

    @open_zoom_mode.setter
    def open_zoom_mode(self, mode: str) -> None:
        if mode not in OPEN_ZOOM_MODES:
            raise ValueError(
                f"unknown open zoom mode {mode!r}; expected one of "
                f"{', '.join(OPEN_ZOOM_MODES)}"
            )
        self._settings.setValue(KEY_OPEN_ZOOM_MODE, mode)

    @property
    def open_indexed_as_truecolour(self) -> bool:
        return self._bool(KEY_OPEN_AS_TRUECOLOUR, DEFAULT_OPEN_AS_TRUECOLOUR)

    @open_indexed_as_truecolour.setter
    def open_indexed_as_truecolour(self, enabled: bool) -> None:
        self._settings.setValue(KEY_OPEN_AS_TRUECOLOUR, bool(enabled))

    @property
    def open_indexed_native_as_truecolour(self) -> bool:
        """Whether the preference above also covers `.daub` documents.

        Stored independently of its parent rather than cleared when the parent
        goes off, so turning the parent back on restores the pair the user last
        chose instead of silently resetting this half.
        """
        return self._bool(
            KEY_OPEN_NATIVE_AS_TRUECOLOUR, DEFAULT_OPEN_NATIVE_AS_TRUECOLOUR
        )

    @open_indexed_native_as_truecolour.setter
    def open_indexed_native_as_truecolour(self, enabled: bool) -> None:
        self._settings.setValue(KEY_OPEN_NATIVE_AS_TRUECOLOUR, bool(enabled))

    @property
    def open_tagged_profile(self) -> str:
        """"keep" or "convert"; anything else stored degrades to the default,
        the same as `open_zoom_mode`."""
        value = self._settings.value(KEY_OPEN_TAGGED_PROFILE, DEFAULT_OPEN_TAGGED_PROFILE)
        if value in OPEN_TAGGED_PROFILE_MODES:
            return value
        return DEFAULT_OPEN_TAGGED_PROFILE

    @open_tagged_profile.setter
    def open_tagged_profile(self, mode: str) -> None:
        if mode not in OPEN_TAGGED_PROFILE_MODES:
            raise ValueError(
                f"unknown tagged profile mode {mode!r}; expected one of "
                f"{', '.join(OPEN_TAGGED_PROFILE_MODES)}"
            )
        self._settings.setValue(KEY_OPEN_TAGGED_PROFILE, mode)

    @property
    def doom_picture_transparent_index(self) -> int:
        """The palette index a Doom picture's gaps open as.

        Anything stored that is not an int from 0 to 255 falls back to the
        default, the same way `new_image_size` degrades: the ini backend hands
        every value back as a string, and a corrupted or hand-edited file must
        degrade, never make Open raise.
        """
        raw = self._settings.value(
            KEY_DOOM_PICTURE_TRANSPARENT_INDEX, DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX
        )
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX
        if not 0 <= value <= 255:
            return DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX
        return value

    @doom_picture_transparent_index.setter
    def doom_picture_transparent_index(self, index: int) -> None:
        self._settings.setValue(KEY_DOOM_PICTURE_TRANSPARENT_INDEX, int(index))

    @property
    def hidpi_mode(self) -> str:
        value = self._settings.value(KEY_HIDPI_MODE, DEFAULT_HIDPI_MODE)
        return value if isinstance(value, str) and value else DEFAULT_HIDPI_MODE

    @hidpi_mode.setter
    def hidpi_mode(self, mode: str) -> None:
        self._settings.setValue(KEY_HIDPI_MODE, str(mode))

    @property
    def colour_readout_mode(self) -> str:
        value = self._settings.value(
            KEY_COLOUR_READOUT_MODE, DEFAULT_COLOUR_READOUT_MODE
        )
        if value in COLOUR_READOUT_MODES:
            return value
        return DEFAULT_COLOUR_READOUT_MODE

    @colour_readout_mode.setter
    def colour_readout_mode(self, mode: str) -> None:
        if mode not in COLOUR_READOUT_MODES:
            raise ValueError(
                f"unknown colour readout mode {mode!r}; expected one of "
                f"{', '.join(COLOUR_READOUT_MODES)}"
            )
        self._settings.setValue(KEY_COLOUR_READOUT_MODE, mode)

    @property
    def levels_gamma_numbering(self) -> str:
        value = self._settings.value(
            KEY_LEVELS_GAMMA_NUMBERING, DEFAULT_LEVELS_GAMMA_NUMBERING
        )
        if value in LEVELS_GAMMA_NUMBERINGS:
            return value
        return DEFAULT_LEVELS_GAMMA_NUMBERING

    @levels_gamma_numbering.setter
    def levels_gamma_numbering(self, mode: str) -> None:
        if mode not in LEVELS_GAMMA_NUMBERINGS:
            raise ValueError(
                f"unknown Levels gamma numbering {mode!r}; expected one of "
                f"{', '.join(LEVELS_GAMMA_NUMBERINGS)}"
            )
        self._settings.setValue(KEY_LEVELS_GAMMA_NUMBERING, mode)

    @property
    def new_image_size(self) -> tuple[int, int]:
        """The size File > New builds a document at.

        Any stored value that is not a positive int falls back to the
        default, the same way a bad `hidpi_mode` string does: a corrupted
        or hand-edited ini file must degrade, never crash New.
        """
        width = self._settings.value(KEY_NEW_IMAGE_WIDTH, DEFAULT_NEW_IMAGE_WIDTH)
        height = self._settings.value(KEY_NEW_IMAGE_HEIGHT, DEFAULT_NEW_IMAGE_HEIGHT)
        try:
            width, height = int(width), int(height)
        except (TypeError, ValueError):
            return (DEFAULT_NEW_IMAGE_WIDTH, DEFAULT_NEW_IMAGE_HEIGHT)
        if width <= 0 or height <= 0:
            return (DEFAULT_NEW_IMAGE_WIDTH, DEFAULT_NEW_IMAGE_HEIGHT)
        return (width, height)

    @new_image_size.setter
    def new_image_size(self, size: tuple[int, int]) -> None:
        width, height = size
        self._settings.setValue(KEY_NEW_IMAGE_WIDTH, int(width))
        self._settings.setValue(KEY_NEW_IMAGE_HEIGHT, int(height))

    @property
    def new_image_white_background(self) -> bool:
        """Whether File > New fills the background opaque white."""
        return self._bool(
            KEY_NEW_IMAGE_WHITE_BACKGROUND, DEFAULT_NEW_IMAGE_WHITE_BACKGROUND
        )

    @new_image_white_background.setter
    def new_image_white_background(self, enabled: bool) -> None:
        self._settings.setValue(KEY_NEW_IMAGE_WHITE_BACKGROUND, bool(enabled))

    @property
    def new_image_skip_dialog(self) -> bool:
        """Whether File > New reuses a truecolour last answer without asking.

        Through `_bool` for the reason `confirm_discard` gives: a stored
        `False` comes back from the ini file as the truthy string "false".
        """
        return self._bool(KEY_NEW_IMAGE_SKIP_DIALOG, DEFAULT_NEW_IMAGE_SKIP_DIALOG)

    @new_image_skip_dialog.setter
    def new_image_skip_dialog(self, enabled: bool) -> None:
        self._settings.setValue(KEY_NEW_IMAGE_SKIP_DIALOG, bool(enabled))

    @property
    def new_image_open_on_last(self) -> bool:
        """Whether the File > New dialog opens on the last answer. Through
        `_bool`, like its neighbour."""
        return self._bool(KEY_NEW_IMAGE_OPEN_ON_LAST, DEFAULT_NEW_IMAGE_OPEN_ON_LAST)

    @new_image_open_on_last.setter
    def new_image_open_on_last(self, enabled: bool) -> None:
        self._settings.setValue(KEY_NEW_IMAGE_OPEN_ON_LAST, bool(enabled))

    @property
    def last_new_image(self) -> NewImageAnswer | None:
        """The New dialog's last accepted answer, or None if there is none.

        None rather than a default when the size is absent or unreadable,
        since "no answer yet" is a state the caller acts on: it opens the
        dialog rather than building an image nobody asked for.
        """
        width = self._settings.value(KEY_LAST_NEW_IMAGE_WIDTH)
        height = self._settings.value(KEY_LAST_NEW_IMAGE_HEIGHT)
        try:
            width, height = int(width), int(height)
        except (TypeError, ValueError):
            return None
        if width <= 0 or height <= 0:
            return None
        return NewImageAnswer(
            size=(width, height),
            white_background=self._bool(
                KEY_LAST_NEW_IMAGE_WHITE_BACKGROUND, DEFAULT_NEW_IMAGE_WHITE_BACKGROUND
            ),
            indexed=self._bool(KEY_LAST_NEW_IMAGE_INDEXED, False),
        )

    @last_new_image.setter
    def last_new_image(self, answer: NewImageAnswer) -> None:
        width, height = answer.size
        self._settings.setValue(KEY_LAST_NEW_IMAGE_WIDTH, int(width))
        self._settings.setValue(KEY_LAST_NEW_IMAGE_HEIGHT, int(height))
        self._settings.setValue(
            KEY_LAST_NEW_IMAGE_WHITE_BACKGROUND, bool(answer.white_background)
        )
        self._settings.setValue(KEY_LAST_NEW_IMAGE_INDEXED, bool(answer.indexed))

    @property
    def slicer_grid(self) -> SlicerGrid:
        """The sprite sheet dialog's last accepted grid, each field checked.

        A missing or damaged field degrades to its default alone. A pair is
        one unit: with either half unreadable the whole pair defaults, since a
        half-remembered cell is a shape nobody chose.
        """
        stored = self._settings.value(KEY_SLICER_MODE)
        mode = SlicerMode.SIZE
        if stored in (SlicerMode.COUNT.value, SlicerMode.DETECT.value):
            mode = SlicerMode(stored)
        align = self._settings.value(KEY_SLICER_ALIGN)
        return SlicerGrid(
            mode=mode,
            cell=self._ranged_pair(KEY_SLICER_CELL_WIDTH, KEY_SLICER_CELL_HEIGHT, 1),
            count=self._ranged_pair(KEY_SLICER_COLUMNS, KEY_SLICER_ROWS, 1)
            or DEFAULT_SLICER_COUNT,
            margin=self._ranged_pair(KEY_SLICER_MARGIN_X, KEY_SLICER_MARGIN_Y, 0)
            or DEFAULT_SLICER_MARGIN,
            spacing=self._ranged_pair(KEY_SLICER_SPACING_X, KEY_SLICER_SPACING_Y, 0)
            or DEFAULT_SLICER_SPACING,
            skip_empty=self._strict_bool(
                KEY_SLICER_SKIP_EMPTY, DEFAULT_SLICER_SKIP_EMPTY
            ),
            merge=self._ranged_int(
                KEY_SLICER_MERGE, DEFAULT_SLICER_MERGE, 0, MAX_SLICER_MERGE
            ),
            align=align if align in SLICER_ALIGNS else DEFAULT_SLICER_ALIGN,
        )

    @property
    def batch_save_fields(self) -> BatchSaveFields:
        """Save Batch As's last accepted fields, each checked alone."""
        pattern = self._settings.value(KEY_BATCH_SAVE_PATTERN)
        letter = self._settings.value(KEY_BATCH_SAVE_LETTER_START)
        fmt = self._settings.value(KEY_BATCH_SAVE_FORMAT)
        writable = {exts[0] for _, exts in formats.WRITABLE_FORMATS}
        return BatchSaveFields(
            pattern=pattern
            if isinstance(pattern, str) and pattern
            else DEFAULT_BATCH_SAVE_PATTERN,
            number_start=self._ranged_int(
                KEY_BATCH_SAVE_NUMBER_START,
                DEFAULT_BATCH_SAVE_NUMBER_START,
                0,
                MAX_BATCH_SAVE_NUMBER_START,
            ),
            letter_start=letter
            if isinstance(letter, str) and len(letter) == 1 and "A" <= letter <= "Z"
            else DEFAULT_BATCH_SAVE_LETTER_START,
            format=fmt if fmt in writable else "",
        )

    @batch_save_fields.setter
    def batch_save_fields(self, fields: BatchSaveFields) -> None:
        for key, value, default in (
            (KEY_BATCH_SAVE_PATTERN, str(fields.pattern), DEFAULT_BATCH_SAVE_PATTERN),
            (
                KEY_BATCH_SAVE_NUMBER_START,
                int(fields.number_start),
                DEFAULT_BATCH_SAVE_NUMBER_START,
            ),
            (
                KEY_BATCH_SAVE_LETTER_START,
                str(fields.letter_start),
                DEFAULT_BATCH_SAVE_LETTER_START,
            ),
            (KEY_BATCH_SAVE_FORMAT, str(fields.format), ""),
        ):
            if value == default:
                self._settings.remove(key)
            else:
                self._settings.setValue(key, value)

    @slicer_grid.setter
    def slicer_grid(self, grid: SlicerGrid) -> None:
        mode = SlicerMode(grid.mode)
        if mode is SlicerMode.SIZE:
            self._settings.remove(KEY_SLICER_MODE)
        else:
            self._settings.setValue(KEY_SLICER_MODE, mode.value)
        for key, value, default in (
            (KEY_SLICER_MERGE, int(grid.merge), DEFAULT_SLICER_MERGE),
            (KEY_SLICER_ALIGN, str(grid.align), DEFAULT_SLICER_ALIGN),
        ):
            if value == default:
                self._settings.remove(key)
            else:
                self._settings.setValue(key, value)
        for keys, value, default in (
            ((KEY_SLICER_CELL_WIDTH, KEY_SLICER_CELL_HEIGHT), grid.cell, None),
            ((KEY_SLICER_COLUMNS, KEY_SLICER_ROWS), grid.count, DEFAULT_SLICER_COUNT),
            ((KEY_SLICER_MARGIN_X, KEY_SLICER_MARGIN_Y), grid.margin, DEFAULT_SLICER_MARGIN),
            (
                (KEY_SLICER_SPACING_X, KEY_SLICER_SPACING_Y),
                grid.spacing,
                DEFAULT_SLICER_SPACING,
            ),
        ):
            if value is None or tuple(value) == default:
                for key in keys:
                    self._settings.remove(key)
            else:
                for key, part in zip(keys, value):
                    self._settings.setValue(key, int(part))
        if bool(grid.skip_empty) == DEFAULT_SLICER_SKIP_EMPTY:
            self._settings.remove(KEY_SLICER_SKIP_EMPTY)
        else:
            self._settings.setValue(KEY_SLICER_SKIP_EMPTY, bool(grid.skip_empty))

    @property
    def packer_layout(self) -> PackerLayout:
        """Pack into Sheet's last accepted margin and spacing, each pair
        degrading to its default alone when missing or damaged."""
        return PackerLayout(
            margin=self._ranged_pair(KEY_PACKER_MARGIN_X, KEY_PACKER_MARGIN_Y, 0)
            or DEFAULT_PACKER_MARGIN,
            spacing=self._ranged_pair(KEY_PACKER_SPACING_X, KEY_PACKER_SPACING_Y, 0)
            or DEFAULT_PACKER_SPACING,
        )

    @packer_layout.setter
    def packer_layout(self, layout: PackerLayout) -> None:
        for keys, value, default in (
            ((KEY_PACKER_MARGIN_X, KEY_PACKER_MARGIN_Y), layout.margin, DEFAULT_PACKER_MARGIN),
            (
                (KEY_PACKER_SPACING_X, KEY_PACKER_SPACING_Y),
                layout.spacing,
                DEFAULT_PACKER_SPACING,
            ),
        ):
            if tuple(value) == default:
                for key in keys:
                    self._settings.remove(key)
            else:
                for key, part in zip(keys, value):
                    self._settings.setValue(key, int(part))

    def _ranged_pair(self, first: str, second: str, low: int) -> tuple[int, int] | None:
        """Two stored ints within `low..MAX_DIMENSION`, or None if either is
        missing or damaged."""
        # The dialog's own spin limit; imported here to keep widgets out of
        # this module's import.
        from daubed.ui.geometry_dialog import MAX_DIMENSION

        pair = []
        for key in (first, second):
            value = self._settings.value(key)
            if value is None or isinstance(value, bool):
                return None
            try:
                value = int(value)
            except (TypeError, ValueError):
                return None
            if not low <= value <= MAX_DIMENSION:
                return None
            pair.append(value)
        return pair[0], pair[1]

    @property
    def brightmap_answer(self) -> brightmap.BrightmapAnswer:
        """Last accepted brightmap fields, independent of the next palette."""
        default = brightmap.BrightmapAnswer()
        raw = self._settings.value(KEY_BRIGHTMAP_ANSWER)
        if not isinstance(raw, str):
            return default
        try:
            fields = json.loads(raw)
        except (ValueError, RecursionError):
            return default
        if not isinstance(fields, dict):
            return default

        mode = fields.get("mode")
        if mode not in ("indices", "brightness", "selection"):
            mode = default.mode
        ranges = fields.get("indices")
        indices = default.indices
        if isinstance(ranges, str):
            try:
                indices = brightmap.parse_index_ranges(ranges)
            except ValueError:
                pass
        numbers = {}
        for option in brightmap.OPTIONS:
            value = fields.get(option.name)
            numbers[option.name] = option.clamp(value) if type(value) is int else option.default
        return brightmap.BrightmapAnswer(mode=mode, indices=indices, **numbers)

    @brightmap_answer.setter
    def brightmap_answer(self, answer: brightmap.BrightmapAnswer) -> None:
        default = brightmap.BrightmapAnswer()
        fields = {}
        if answer.mode != default.mode:
            fields["mode"] = answer.mode
        if answer.indices != default.indices:
            fields["indices"] = brightmap.format_index_ranges(answer.indices)
        for option in brightmap.OPTIONS:
            value = option.clamp(getattr(answer, option.name))
            if value != option.default:
                fields[option.name] = value
        if fields:
            self._settings.setValue(KEY_BRIGHTMAP_ANSWER, json.dumps(fields))
        else:
            self._settings.remove(KEY_BRIGHTMAP_ANSWER)

    def _strict_bool(self, key: str, default: bool) -> bool:
        """`_bool`, except that an unrecognised string is `default` rather
        than False: "banana" is damage, not an answer."""
        value = self._settings.value(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("true", "1", "yes"):
                return True
            if text in ("false", "0", "no"):
                return False
        return default

    @property
    def confirm_discard(self) -> bool:
        """Whether discarding unsaved work asks first.

        Through `_bool` and not a direct read, which is load-bearing here
        rather than stylistic: the ini backend hands `False` back as the
        string "false", and every non-empty string is truthy, so a direct read
        would make this the one toggle nobody could turn off.
        """
        return self._bool(KEY_CONFIRM_DISCARD, DEFAULT_CONFIRM_DISCARD)

    @confirm_discard.setter
    def confirm_discard(self, enabled: bool) -> None:
        self._settings.setValue(KEY_CONFIRM_DISCARD, bool(enabled))

    @property
    def reopen_activates_existing(self) -> bool:
        """Whether opening an already-open file switches to the open copy.

        Through `_bool` for the same reason as `confirm_discard`: a stored
        `False` comes back from the ini file as the truthy string "false".
        """
        return self._bool(
            KEY_REOPEN_ACTIVATES_EXISTING, DEFAULT_REOPEN_ACTIVATES_EXISTING
        )

    @reopen_activates_existing.setter
    def reopen_activates_existing(self, enabled: bool) -> None:
        self._settings.setValue(KEY_REOPEN_ACTIVATES_EXISTING, bool(enabled))

    @property
    def selection_shade_colour(self) -> str:
        """The selection wash colour as a CSS-style string, or "" for none.

        Never validated as a colour here: this module has no business knowing
        what a colour is, and the canvas already degrades an unparseable one to
        no shading rather than raising.
        """
        value = self._settings.value(
            KEY_SELECTION_SHADE_COLOUR, DEFAULT_SELECTION_SHADE_COLOUR
        )
        return value if isinstance(value, str) else DEFAULT_SELECTION_SHADE_COLOUR

    @selection_shade_colour.setter
    def selection_shade_colour(self, colour: str) -> None:
        self._settings.setValue(KEY_SELECTION_SHADE_COLOUR, str(colour or ""))

    @property
    def document_thumbnail_size(self) -> int:
        """The document strip's thumbnail side, in pixels.

        Any stored value that is not an int, or falls outside
        `MIN_`/`MAX_DOCUMENT_THUMBNAIL_SIZE`, degrades to the default, the
        same way a non-positive `new_image_size` does: a hand-edited or
        corrupted ini file must not stop the strip building.
        """
        value = self._settings.value(
            KEY_DOCUMENT_THUMBNAIL_SIZE, DEFAULT_DOCUMENT_THUMBNAIL_SIZE
        )
        try:
            value = int(value)
        except (TypeError, ValueError):
            return DEFAULT_DOCUMENT_THUMBNAIL_SIZE
        if value < MIN_DOCUMENT_THUMBNAIL_SIZE or value > MAX_DOCUMENT_THUMBNAIL_SIZE:
            return DEFAULT_DOCUMENT_THUMBNAIL_SIZE
        return value

    @document_thumbnail_size.setter
    def document_thumbnail_size(self, box: int) -> None:
        box = max(MIN_DOCUMENT_THUMBNAIL_SIZE, min(MAX_DOCUMENT_THUMBNAIL_SIZE, int(box)))
        self._settings.setValue(KEY_DOCUMENT_THUMBNAIL_SIZE, box)

    @property
    def layer_thumbnail_size(self) -> int:
        """The Layers panel's thumbnail side in pixels, or 0 for Off.

        Anything else outside `MIN_`/`MAX_LAYER_THUMBNAIL_SIZE`, or not an int,
        degrades to the default, as `document_thumbnail_size` does.
        """
        value = self._settings.value(
            KEY_LAYER_THUMBNAIL_SIZE, DEFAULT_LAYER_THUMBNAIL_SIZE
        )
        try:
            value = int(value)
        except (TypeError, ValueError):
            return DEFAULT_LAYER_THUMBNAIL_SIZE
        if value == LAYER_THUMBNAILS_OFF:
            return value
        if value < MIN_LAYER_THUMBNAIL_SIZE or value > MAX_LAYER_THUMBNAIL_SIZE:
            return DEFAULT_LAYER_THUMBNAIL_SIZE
        return value

    @layer_thumbnail_size.setter
    def layer_thumbnail_size(self, box: int) -> None:
        box = int(box)
        if box <= LAYER_THUMBNAILS_OFF:
            box = LAYER_THUMBNAILS_OFF
        else:
            box = max(MIN_LAYER_THUMBNAIL_SIZE, min(MAX_LAYER_THUMBNAIL_SIZE, box))
        self._settings.setValue(KEY_LAYER_THUMBNAIL_SIZE, box)

    @property
    def onion_before(self) -> int:
        """Past frames the onion skin ghosts. Anything stored outside
        `MIN_`/`MAX_ONION_COUNT`, or not an int, degrades to the default."""
        return self._ranged_int(
            KEY_ONION_BEFORE, DEFAULT_ONION_COUNT, MIN_ONION_COUNT, MAX_ONION_COUNT
        )

    @onion_before.setter
    def onion_before(self, count: int) -> None:
        self._settings.setValue(
            KEY_ONION_BEFORE, max(MIN_ONION_COUNT, min(MAX_ONION_COUNT, int(count)))
        )

    @property
    def onion_after(self) -> int:
        """Future frames the onion skin ghosts, degrading as `onion_before`."""
        return self._ranged_int(
            KEY_ONION_AFTER, DEFAULT_ONION_COUNT, MIN_ONION_COUNT, MAX_ONION_COUNT
        )

    @onion_after.setter
    def onion_after(self, count: int) -> None:
        self._settings.setValue(
            KEY_ONION_AFTER, max(MIN_ONION_COUNT, min(MAX_ONION_COUNT, int(count)))
        )

    @property
    def onion_opacity(self) -> int:
        """The nearest ghost's opacity in percent, degrading as `onion_before`."""
        return self._ranged_int(
            KEY_ONION_OPACITY, DEFAULT_ONION_OPACITY, MIN_ONION_OPACITY, MAX_ONION_OPACITY
        )

    @onion_opacity.setter
    def onion_opacity(self, percent: int) -> None:
        self._settings.setValue(
            KEY_ONION_OPACITY,
            max(MIN_ONION_OPACITY, min(MAX_ONION_OPACITY, int(percent))),
        )

    @property
    def onion_tint(self) -> bool:
        """Through `_bool`: the ini backend reads a stored False back as "false"."""
        return self._bool(KEY_ONION_TINT, DEFAULT_ONION_TINT)

    @onion_tint.setter
    def onion_tint(self, enabled: bool) -> None:
        self._settings.setValue(KEY_ONION_TINT, bool(enabled))

    @property
    def onion_wrap(self) -> bool:
        return self._bool(KEY_ONION_WRAP, DEFAULT_ONION_WRAP)

    @onion_wrap.setter
    def onion_wrap(self, enabled: bool) -> None:
        self._settings.setValue(KEY_ONION_WRAP, bool(enabled))

    @property
    def palette_preview(self) -> dict:
        """The Palette Preview dock's remembered values, every one checked.

        A missing or damaged entry degrades to its default rather than
        failing, and a remembered colormap source that no longer exists is
        dropped on read, the `recent_files` rule. Stored as one JSON string
        for `_stored_recent`'s reason: the ini backend mangles lists.
        """
        result = default_palette_preview()
        raw = self._settings.value(KEY_PALETTE_PREVIEW)
        try:
            stored = json.loads(raw) if isinstance(raw, str) and raw else {}
        except (ValueError, RecursionError):
            stored = {}
        if not isinstance(stored, dict):
            return result
        source = stored.get("source")
        if isinstance(source, str) and source and Path(source).exists():
            result["source"] = source
            table = stored.get("table")
            if isinstance(table, str):
                result["table"] = table
        fade = stored.get("fade")
        if (
            isinstance(fade, list)
            and len(fade) == 3
            and all(_is_int(c) and 0 <= c <= 255 for c in fade)
        ):
            result["fade"] = list(fade)
        for key, low, high in (
            ("row", 0, 255),
            ("speed", MIN_CYCLE_SPEED, MAX_CYCLE_SPEED),
            ("first", 0, 255),
            ("last", 0, 255),
        ):
            value = stored.get(key)
            if _is_int(value) and low <= value <= high:
                result[key] = value
        return result

    @palette_preview.setter
    def palette_preview(self, values: dict) -> None:
        self._settings.setValue(KEY_PALETTE_PREVIEW, json.dumps(dict(values)))

    @property
    def sprite_check_rules(self) -> dict[str, bool]:
        """The stored rule switches, or `{}` for anything but a JSON object of
        string to bool. Unknown ids are kept: a later build may know them."""
        raw = self._settings.value(KEY_SPRITE_CHECK_RULES)
        try:
            stored = json.loads(raw) if isinstance(raw, str) and raw else {}
        except (ValueError, RecursionError):
            stored = {}
        return read_switches(stored)

    @sprite_check_rules.setter
    def sprite_check_rules(self, values: dict[str, bool]) -> None:
        if values:
            self._settings.setValue(KEY_SPRITE_CHECK_RULES, json.dumps(dict(values)))
        else:
            self._settings.remove(KEY_SPRITE_CHECK_RULES)

    @property
    def reference(self) -> dict:
        """The Reference panel's remembered list and settings, every one
        checked. A listed file that no longer exists is dropped on read, the
        `recent_files` rule, and a shown entry not in the list reads as None."""
        result = default_reference()
        raw = self._settings.value(KEY_REFERENCE)
        try:
            stored = json.loads(raw) if isinstance(raw, str) and raw else {}
        except (ValueError, RecursionError):
            stored = {}
        if not isinstance(stored, dict):
            return result
        paths = stored.get("paths")
        if isinstance(paths, list):
            seen = []
            for path in paths:
                if isinstance(path, str) and path and path not in seen and _is_file(path):
                    seen.append(path)
            result["paths"] = seen
        shown = stored.get("shown")
        if isinstance(shown, str) and shown in result["paths"]:
            result["shown"] = shown
        for key, choices in (("placement", REFERENCE_PLACEMENTS), ("size", REFERENCE_SIZE_MODES)):
            if stored.get(key) in choices:
                result[key] = stored[key]
        for key, low, high in (
            ("opacity", 0, 100),
            ("offset_x", -MAX_REFERENCE_OFFSET, MAX_REFERENCE_OFFSET),
            ("offset_y", -MAX_REFERENCE_OFFSET, MAX_REFERENCE_OFFSET),
        ):
            value = stored.get(key)
            if _is_int(value) and low <= value <= high:
                result[key] = value
        return result

    @reference.setter
    def reference(self, values: dict) -> None:
        self._settings.setValue(KEY_REFERENCE, json.dumps(dict(values)))

    @property
    def tiling_lattice(self) -> TilingLattice:
        """The last accepted tiling intervals, shift and copy counts, each
        entry checked.

        A missing or damaged entry degrades to its default alone: an interval
        or a count must be an integer in `1..MAX_TILING_FIELD` and the shift
        one in `0..MAX_TILING_FIELD`. A value that is not a JSON object reads
        as all defaults. The counts are written only when set, so an object
        from a build before them reads them as unlimited.
        """
        # The dialog's own spin limit; imported here to keep widgets out of
        # this module's import.
        from daubed.ui.tiling_dialog import MAX_TILING_FIELD

        raw = self._settings.value(KEY_TILING_LATTICE)
        try:
            stored = json.loads(raw) if isinstance(raw, str) and raw else {}
        except (ValueError, RecursionError):
            stored = {}
        if not isinstance(stored, dict):
            return TilingLattice()
        positive = {}
        for key in ("across", "down", "count_across", "count_down"):
            value = stored.get(key)
            ok = _is_int(value) and 1 <= value <= MAX_TILING_FIELD
            positive[key] = value if ok else None
        shift = stored.get("shift")
        if not (_is_int(shift) and 0 <= shift <= MAX_TILING_FIELD):
            shift = 0
        return TilingLattice(shift=shift, **positive)

    @tiling_lattice.setter
    def tiling_lattice(self, lattice: TilingLattice) -> None:
        stored = {}
        if lattice.across is not None:
            stored["across"] = int(lattice.across)
        if lattice.down is not None:
            stored["down"] = int(lattice.down)
        if lattice.shift:
            stored["shift"] = int(lattice.shift)
        for key in ("count_across", "count_down"):
            if getattr(lattice, key) is not None:
                stored[key] = int(getattr(lattice, key))
        if stored:
            self._settings.setValue(KEY_TILING_LATTICE, json.dumps(stored))
        else:
            self._settings.remove(KEY_TILING_LATTICE)

    @property
    def default_primary_colour(self) -> str:
        default = DEFAULT_DEFAULT_PRIMARY_COLOUR
        value = self._settings.value(KEY_DEFAULT_PRIMARY_COLOUR, default)
        return value if isinstance(value, str) and value else default

    @default_primary_colour.setter
    def default_primary_colour(self, colour: str) -> None:
        self._settings.setValue(
            KEY_DEFAULT_PRIMARY_COLOUR, str(colour or DEFAULT_DEFAULT_PRIMARY_COLOUR)
        )

    @property
    def default_secondary_colour(self) -> str:
        default = DEFAULT_DEFAULT_SECONDARY_COLOUR
        value = self._settings.value(KEY_DEFAULT_SECONDARY_COLOUR, default)
        return value if isinstance(value, str) and value else default

    @default_secondary_colour.setter
    def default_secondary_colour(self, colour: str) -> None:
        default = DEFAULT_DEFAULT_SECONDARY_COLOUR
        self._settings.setValue(KEY_DEFAULT_SECONDARY_COLOUR, str(colour or default))

    @property
    def favourite_colours(self) -> list:
        """The stored favourites list, entries untouched. `[]` for a blob that
        is not JSON or not a list.

        **Entries are deliberately not checked here**, unlike `document_groups`:
        whether a string is a colour is `FavouriteColours.from_json_ready`'s
        question, and it already drops bad entries, repeats and overflow.
        """
        raw = self._settings.value(KEY_FAVOURITE_COLOURS)
        if not isinstance(raw, str) or not raw:
            return []
        try:
            stored = json.loads(raw)
        except (ValueError, RecursionError):
            return []
        if not isinstance(stored, list):
            return []
        return stored

    @favourite_colours.setter
    def favourite_colours(self, colours: list[str]) -> None:
        self._settings.setValue(KEY_FAVOURITE_COLOURS, json.dumps(list(colours)))

    @property
    def has_favourite_colours(self) -> bool:
        """Whether a favourites collection was ever stored, damaged or not.

        Separate from `favourite_colours`, which reads `[]` for an absent key,
        an explicit empty list and a corrupt blob alike: only an absent key is
        a first run. Reading it never writes.
        """
        return self._settings.contains(KEY_FAVOURITE_COLOURS)

    @property
    def keep_favourites(self) -> bool:
        """Whether a launch brings back the stored favourites. Through `_bool`
        for the reason `confirm_discard` gives."""
        return self._bool(KEY_KEEP_FAVOURITES, DEFAULT_KEEP_FAVOURITES)

    @keep_favourites.setter
    def keep_favourites(self, enabled: bool) -> None:
        self._settings.setValue(KEY_KEEP_FAVOURITES, bool(enabled))

    @property
    def favourite_rows(self) -> int:
        """Preferred visible rows of the favourites strip.

        Anything that is not a whole number within `MIN_`/`MAX_FAVOURITE_ROWS`
        is the default, a bool and a fractional value included: `int()` would
        quietly read True as 1 and 2.5 as 2.
        """
        return _bounded_whole_number(
            self._settings.value(KEY_FAVOURITE_ROWS, DEFAULT_FAVOURITE_ROWS),
            MIN_FAVOURITE_ROWS,
            MAX_FAVOURITE_ROWS,
            DEFAULT_FAVOURITE_ROWS,
        )

    @favourite_rows.setter
    def favourite_rows(self, rows: int) -> None:
        rows = max(MIN_FAVOURITE_ROWS, min(MAX_FAVOURITE_ROWS, int(rows)))
        self._settings.setValue(KEY_FAVOURITE_ROWS, rows)

    @property
    def favourite_columns(self) -> int:
        """Swatches per row of the favourites strip, or 0 for Auto. Read
        exactly as `favourite_rows` is: anything else is the default."""
        return _bounded_whole_number(
            self._settings.value(KEY_FAVOURITE_COLUMNS, DEFAULT_FAVOURITE_COLUMNS),
            MIN_FAVOURITE_COLUMNS,
            MAX_FAVOURITE_COLUMNS,
            DEFAULT_FAVOURITE_COLUMNS,
        )

    @favourite_columns.setter
    def favourite_columns(self, columns: int) -> None:
        columns = max(MIN_FAVOURITE_COLUMNS, min(MAX_FAVOURITE_COLUMNS, int(columns)))
        self._settings.setValue(KEY_FAVOURITE_COLUMNS, columns)

    @property
    def tool_defaults(self) -> dict[str, dict[str, bool | int | str | list[int]]]:
        """Stored option defaults per tool. Empty, and never partial garbage.

        Anything that is not a dict of dicts of numbers, strings, flags or
        four-number colours is discarded rather than repaired: the tool clamps
        whatever survives into its own range, so the worst a hand-edited file
        can do is put a brush back at its default. A colour reads back as a
        list, which the option's `clamp` turns into its tuple.

        **A whole number stays a number and a choice stays a string**, rather
        than everything being coerced with `int()`. This used to accept
        numbers only, in both directions, so a choice option was *silently
        dropped* on the way out (it failed the type filter) and *raised* on the
        way in (`int("contiguous")`), which is two different failures for one
        missing case.

        **A flag stays a flag.** It used to be excluded, since `bool` is a
        subclass of `int` and would come back as 0 or 1 having gone in as a
        flag. That was true of the ini-direct key this replaced; this one is
        JSON inside one string, so `True` is written `true` and read back as a
        real `bool`, provided the write side short-circuits `bool` ahead of
        its `int()` narrowing.

        **Which option names are legitimate is not decided here.** This layer
        answers "does this round-trip", and `tools.defaults.prune_to_overrides`
        answers "does this tool own this option", a distinction that matters
        because the selection tools' shared combine mode round-trips perfectly
        well and must still never appear under a tool's name.
        """
        raw = self._settings.value(KEY_TOOL_DEFAULTS)
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            stored = json.loads(raw)
        except (ValueError, RecursionError):
            return {}
        if not isinstance(stored, dict):
            return {}
        clean: dict[str, dict[str, bool | int | str | list[int]]] = {}
        for tool, options in stored.items():
            if not isinstance(tool, str) or not isinstance(options, dict):
                continue
            clean[tool] = {
                name: _stored_option_value(value)
                for name, value in options.items()
                if isinstance(name, str) and _is_storable_option(value)
            }
        return clean

    @tool_defaults.setter
    def tool_defaults(self, values: dict[str, dict[str, bool | int | str | tuple]]) -> None:
        self._settings.setValue(
            KEY_TOOL_DEFAULTS,
            json.dumps(
                {
                    tool: {
                        name: _stored_option_value(value)
                        for name, value in options.items()
                        if _is_storable_option(value)
                    }
                    for tool, options in values.items()
                }
            ),
        )

    @property
    def document_groups(self) -> list[dict]:
        """Stored named groups, as plain dicts. `[]` rather than partial
        garbage, the same rule `tool_defaults` follows.

        Anything that is not a list of dicts, or a dict missing `name`
        (str), `paths` (list of str) or `collapsed` (bool), is **discarded
        rather than repaired**: an entry `DocumentGroups.from_json_ready`
        could not build is worse kept than dropped, since a group with a
        member that is not really a path string would raise deep inside
        `Path()` the first time anything tried to open it, rather than at
        the moment the bad config was read.
        """
        raw = self._settings.value(KEY_DOCUMENT_GROUPS)
        if not isinstance(raw, str) or not raw:
            return []
        try:
            stored = json.loads(raw)
        except (ValueError, RecursionError):
            return []
        if not isinstance(stored, list):
            return []
        clean: list[dict] = []
        for entry in stored:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            paths = entry.get("paths")
            collapsed = entry.get("collapsed")
            if not isinstance(name, str):
                continue
            if not isinstance(paths, list) or not all(
                isinstance(p, str) for p in paths
            ):
                continue
            if not isinstance(collapsed, bool):
                continue
            clean.append({"name": name, "paths": paths, "collapsed": collapsed})
        return clean

    @document_groups.setter
    def document_groups(self, groups: list[dict]) -> None:
        self._settings.setValue(KEY_DOCUMENT_GROUPS, json.dumps(list(groups)))

    @property
    def default_selection_mode(self) -> str:
        """The combine mode every selection tool starts a session on.

        Degraded through the option's own `clamp`, which already falls back to
        the default for a value an older build no longer offers, so this
        needs no list of its own to go stale against the one in `select.py`.
        """
        option = _combine_option()
        value = self._settings.value(KEY_DEFAULT_SELECTION_MODE, option.default)
        return option.clamp(value if isinstance(value, str) else option.default)

    @default_selection_mode.setter
    def default_selection_mode(self, mode: str) -> None:
        option = _combine_option()
        self._settings.setValue(KEY_DEFAULT_SELECTION_MODE, option.clamp(mode))

    @property
    def startup_tool(self) -> str:
        """The tool the window opens on. A name no build offers degrades to
        the pencil rather than leaving the window with no tool at all."""
        from daubed.tools import TOOL_CLASSES

        value = self._settings.value(KEY_STARTUP_TOOL, DEFAULT_STARTUP_TOOL)
        if isinstance(value, str) and value in TOOL_CLASSES:
            return value
        return DEFAULT_STARTUP_TOOL

    @startup_tool.setter
    def startup_tool(self, name: str) -> None:
        from daubed.tools import TOOL_CLASSES

        chosen = name if name in TOOL_CLASSES else DEFAULT_STARTUP_TOOL
        self._settings.setValue(KEY_STARTUP_TOOL, chosen)

    @property
    def show_view_tools(self) -> bool:
        """Whether the Pan and Zoom tools are offered. Through `_bool` for
        `show_brush_outline`'s reason."""
        return self._bool(KEY_SHOW_VIEW_TOOLS, DEFAULT_SHOW_VIEW_TOOLS)

    @show_view_tools.setter
    def show_view_tools(self, enabled: bool) -> None:
        self._settings.setValue(KEY_SHOW_VIEW_TOOLS, bool(enabled))

    @property
    def tool_size_step(self) -> int:
        """Units per press of the large tool-size commands. Read as
        `favourite_rows` is: anything else is the default."""
        return _bounded_whole_number(
            self._settings.value(KEY_TOOL_SIZE_STEP, DEFAULT_TOOL_SIZE_STEP),
            MIN_TOOL_SIZE_STEP,
            MAX_TOOL_SIZE_STEP,
            DEFAULT_TOOL_SIZE_STEP,
        )

    @tool_size_step.setter
    def tool_size_step(self, step: int) -> None:
        step = max(MIN_TOOL_SIZE_STEP, min(MAX_TOOL_SIZE_STEP, int(step)))
        self._settings.setValue(KEY_TOOL_SIZE_STEP, step)

    @property
    def shift_resize_aspect(self) -> str:
        """What the Constrain key on a resize handle keeps, degraded through the option's
        own `clamp` as `default_selection_mode` is."""
        from daubed.tools.frame import SHIFT_ASPECT_OPTION

        value = self._settings.value(KEY_SHIFT_RESIZE_ASPECT)
        return SHIFT_ASPECT_OPTION.clamp(value if isinstance(value, str) else None)

    @shift_resize_aspect.setter
    def shift_resize_aspect(self, value: str | None) -> None:
        """`None` removes the key, so the option's default applies. Writers
        pass `frame.shift_aspect_override(value)`, which is `None` at the
        default: this layer stores what it is given and knows no default."""
        if value is None:
            self._settings.remove(KEY_SHIFT_RESIZE_ASPECT)
        else:
            self._settings.setValue(KEY_SHIFT_RESIZE_ASPECT, str(value))

    @property
    def keybinds(self) -> dict[str, str]:
        """Action name to key sequence. Empty until there is a dialog."""
        return self._read_keybinds(KEY_KEYBINDS)

    def _read_keybinds(self, key: str) -> dict[str, str]:
        raw = self._settings.value(key)
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            binds = json.loads(raw)
        except (ValueError, RecursionError):
            return {}
        if not isinstance(binds, dict):
            return {}
        return {k: v for k, v in binds.items() if isinstance(v, str)}

    @keybinds.setter
    def keybinds(self, binds: dict[str, str]) -> None:
        self._settings.setValue(KEY_KEYBINDS, json.dumps(dict(binds)))

    @property
    def secondary_keybinds(self) -> dict[str, str]:
        """Secondary-slot overrides, independent of the primary blob."""
        return self._read_keybinds(KEY_KEYBINDS_SECONDARY)

    @secondary_keybinds.setter
    def secondary_keybinds(self, binds: dict[str, str]) -> None:
        self._settings.setValue(KEY_KEYBINDS_SECONDARY, json.dumps(dict(binds)))

    @property
    def confirmed_addons(self) -> set[tuple[str, str]]:
        """The `(path, digest)` pairs the user has agreed to run.

        A **mutable set, freshly built on every read**, because the loader
        adds to the set it is handed as answers come in and the caller writes
        it back afterwards. Anything that is not a pair of strings is
        discarded rather than repaired: the cost of dropping one is a question
        asked again, and the cost of keeping a malformed one is a file that
        runs without being asked about.
        """
        return self._consent_pairs(KEY_ADDON_CONFIRMED)

    @confirmed_addons.setter
    def confirmed_addons(self, pairs) -> None:
        self._set_consent_pairs(KEY_ADDON_CONFIRMED, pairs)

    @property
    def confirmed_scripts(self) -> set[tuple[str, str]]:
        """The `(path, digest)` pairs the user has agreed to run as scripts,
        read and repaired exactly as `confirmed_addons` is."""
        return self._consent_pairs(KEY_SCRIPT_CONFIRMED)

    @confirmed_scripts.setter
    def confirmed_scripts(self, pairs) -> None:
        self._set_consent_pairs(KEY_SCRIPT_CONFIRMED, pairs)

    def _consent_pairs(self, key: str) -> set[tuple[str, str]]:
        raw = self._settings.value(key)
        if not isinstance(raw, str) or not raw:
            return set()
        try:
            stored = json.loads(raw)
        except (ValueError, RecursionError):
            return set()
        if not isinstance(stored, list):
            return set()
        return {
            (entry[0], entry[1])
            for entry in stored
            if isinstance(entry, list)
            and len(entry) == 2
            and all(isinstance(half, str) for half in entry)
        }

    def _set_consent_pairs(self, key: str, pairs) -> None:
        self._settings.setValue(
            key, json.dumps(sorted([str(path), str(digest)] for path, digest in pairs))
        )

    def _ranged_int(self, key: str, default: int, low: int, high: int) -> int:
        """A stored int within `low..high`, or `default` for anything else."""
        value = self._settings.value(key, default)
        if isinstance(value, bool):
            return default
        try:
            value = int(value)
        except (TypeError, ValueError):
            return default
        return value if low <= value <= high else default

    def _bool(self, key: str, default: bool) -> bool:
        """A stored bool, tolerating the ini backend's string round-trip.

        The ini format has no type information, so a bool written as True comes
        back as the string "true", and every non-empty string is truthy,
        which would make a stored False read as True.
        """
        value = self._settings.value(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return default
