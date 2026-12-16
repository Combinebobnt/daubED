"""The command registry: every shortcut in the program, in one place.

Before this existed, all 23 shortcuts were string literals handed to
`_add_action` at the point the menu item was built. Nothing could enumerate
them, nothing knew their categories, and two actions carrying a key had no id
at all: `E&xit` held `Ctrl+Q` and never reached the window's action table, so
anything walking that table would have missed the one command a user is most
likely to want moved.

**Its own module rather than part of `settings.py`.** The registry is plain
data and `settings.py` is the storage layer; keeping them apart is what lets a
test enumerate the commands without a QSettings, and what stops the storage
contract from growing opinions about what a command is.

**Qt-free on purpose**, like `tools/`. A key sequence is a plain string here
(`"Ctrl+O"`), parsed into a `QKeySequence` only where one is actually applied
to an action. That keeps this importable by anything, including the tests that
check the table's shape without building a window.

**Only overrides are stored, never the whole table.** If a user's config held
every binding, a later build that changed a default would never reach anyone
who had already run the program once. Their config would keep pinning the old
key and the release notes would look wrong. `resolve` is what merges the two,
and it drops a stored id that no longer exists rather than carrying it forever.
"""

from __future__ import annotations

import sys
from typing import NamedTuple


class Command(NamedTuple):
    """One rebindable thing the program can do.

    `id` is what persists, never `label`: a label can be reworded without
    silently orphaning everyone's custom binding for it.

    `label` is the display name, without the menu mnemonic's ampersand. The
    menu item keeps its own ampersanded text, because a mnemonic is a fact
    about the menu rather than about the command, and the two are pinned to
    each other by a test, so they cannot quietly disagree.

    `default` and `secondary` are independent key sequence strings, or `""`
    for an unbound slot. Empty primaries do not promote secondaries.

    `context` is for a radio item whose menu text only names a choice, which
    reads fine under its submenu's title and means nothing in a list of every
    command ("Horizontal" under View > Tiling). It names the choice's group,
    and `listed_label` puts it in front wherever commands are listed away from
    the menu: the keybind editor, the Keyboard Shortcuts window, both filters
    and every notice naming a command. `label` stays the menu text either way.
    """

    id: str
    label: str
    default: str
    secondary: str = ""
    context: str = ""

    @property
    def listed_label(self) -> str:
        """The command's name in a list of commands: `"Tiling: Horizontal"`."""
        return f"{self.context}: {self.label}" if self.context else self.label


SLOTS = 2
PRIMARY = 0
SECONDARY = 1
KEY_JOINER = " or "
Bindings = dict[str, tuple[str, str]]


def bound_keys(pair: tuple[str, str]) -> tuple[str, ...]:
    """Non-empty slots in primary-first order."""
    return tuple(sequence for sequence in pair if sequence)


def describe_keys(pair: tuple[str, str]) -> str:
    """Describe alternatives without confusing them with Qt's chord separator."""
    return KEY_JOINER.join(bound_keys(pair))


#: Which tool each letter selects, decided with the dialog.
#:
#: Mnemonic rather than positional. The Tools panel's order is documented as
#: "the order they arrive in", so number keys would pin the bindings to an
#: order that is explicitly not fixed.
#:
#: The four selection tools deliberately share `S` and cycle on repeat, which
#: is what `CYCLE_GROUPS` below declares. One key to reach a family of
#: variations on one operation beats four letters to remember. The two Move
#: tools share `M` on the same argument: one moves the pixels under the
#: selection and the other moves the outline over them, which is two answers to
#: "move what is selected" rather than two unrelated tools.
TOOL_DEFAULT_KEYS = {
    "pencil": "P",
    "brush": "B",
    "eraser": "E",
    "fill": "F",
    "recolour": "R",
    "shapes": "D",
    "line": "L",
    "text": "T",
    "gradient": "G",
    "eyedropper": "K",
    "clone": "C",
    "smudge": "U",
    "effect_brush": "J",
    "smart_fill_brush": "J",
    "liquify": "W",
    "select": "S",
    "ellipse": "S",
    "lasso": "S",
    "wand": "S",
    "move": "M",
    "bounds": "M",
    "spray": "A",
    # No "pan" or "zoom": hidden by default, so a default key would raise a
    # clash notice, and an editor refusal, naming a tool the user cannot see.
}

#: Command ids that may share one sequence, in the order the key walks them.
#:
#: Written out rather than derived from `TOOL_CLASSES`, whose order is
#: documented as "the order they arrive in", the same reasoning that kept
#: number keys out of `TOOL_DEFAULT_KEYS`. The cycle order is a decision, not
#: whatever the import order happens to be.
CYCLE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("tool-select", "tool-ellipse", "tool-lasso", "tool-wand"),
    ("tool-move", "tool-bounds"),
    ("tool-effect_brush", "tool-smart_fill_brush"),
)

#: Id to the group it belongs to, for lookup without a scan (mirrors `by_id`).
GROUP_OF: dict[str, tuple[str, ...]] = {
    command_id: group for group in CYCLE_GROUPS for command_id in group
}

#: Section titles for the editor, resolved from an id's prefix.
SECTION_TITLES = {
    "file": "File",
    "edit": "Edit",
    "view": "View",
    "layer": "Layers",
    "frame": "Frames",
    "palette": "Palette",
    "tool": "Tools",
    "macro": "Macros",
    "recipe": "Adjustments",
    "script": "Scripts",
    "addon": "Addons",
    "help": "Help",
}

#: Every command that is not a tool, in the order the menus offer them.
#:
#: The ids are the ones the window already keyed its actions by, unchanged.
#: They were category-prefixed and stable before any of this, which is what
#: kept moving the shortcuts in here a no-behaviour-change step.
def _merge_down_default(platform: str = "") -> str:
    """Merge Layer Down's shipped key, which macOS cannot have.

    `Ctrl+M` matches Paint.NET, whose shape this program follows, and is the
    right answer on Linux and Windows. On macOS Qt maps `Ctrl` to Command, and
    **Cmd+M is reserved system-wide for Minimize Window**, so the binding
    would be dead there, and dead in a way that reads as the command being
    broken rather than as the key being taken.

    `Ctrl+E` is Photoshop's Merge Down on macOS, so it is the precedent an
    image editor's users are most likely to already have in their fingers.
    Spelled `Ctrl+` because that is Qt's portable spelling for the Command
    key; nothing here says `Meta`.

    The platform is a parameter, defaulting to the real one, purely so both
    branches are testable from either platform. A rebind that could only be
    checked on the machine nobody has is not checked at all.
    """
    return "Ctrl+E" if (platform or sys.platform) == "darwin" else "Ctrl+M"


_MENU_COMMANDS: tuple[Command, ...] = (
    Command("file-new", "New...", "Ctrl+N"),
    Command("file-open", "Open...", "Ctrl+O"),
    Command("file-clear-recent", "Clear Recent Files", ""),
    Command("file-save", "Save", "Ctrl+S"),
    Command("file-save-as", "Save As...", "Ctrl+Shift+S"),
    Command("file-save-all", "Save All", ""),
    Command("file-save-batch", "Save Batch As...", ""),
    Command("file-close", "Close", "Ctrl+W"),
    Command("file-close-selected", "Close Selected Images", ""),
    Command("file-next-document", "Next Image", "Ctrl+Tab"),
    Command("file-previous-document", "Previous Image", "Ctrl+Shift+Tab"),
    # Absolute targets for key-replaying macros, where "Next Image" from an
    # unknown state is not replayable. Unbound, like most rows.
    Command("file-first-document", "First Image", ""),
    Command("file-last-document", "Last Image", ""),
    Command("file-exit", "Exit", "Ctrl+Q"),
    Command("edit-undo", "Undo", "Ctrl+Z"),
    Command("edit-redo", "Redo", "Ctrl+Shift+Z"),
    # One run over several images undone or redone on all of them at once;
    # Undo and Redo above stay per image. Alt added to their keys, unclaimed.
    Command("edit-undo-across", "Undo Across Images", "Ctrl+Alt+Z"),
    Command("edit-redo-across", "Redo Across Images", "Ctrl+Alt+Shift+Z"),
    Command("edit-cut", "Cut", "Ctrl+X"),
    Command("edit-copy", "Copy", "Ctrl+C"),
    Command("edit-paste", "Paste", "Ctrl+V"),
    Command("edit-paste-from-history", "Paste from History...", "Ctrl+Shift+V"),
    Command("edit-clear-clipboard-history", "Clear Clipboard History", ""),
    Command("edit-copy-selection", "Copy Selection", ""),
    Command("edit-paste-selection", "Paste Selection", ""),
    Command("edit-erase-selection", "Erase Selection", "Delete"),
    Command("edit-select-all", "Select All", "Ctrl+A"),
    Command("edit-deselect", "Deselect", "Ctrl+D"),
    # Paint.NET's key for Invert Selection; unclaimed here when it landed.
    Command("edit-invert-selection", "Invert Selection", "Ctrl+I"),
    Command("edit-select-colour", "Select by Colour...", ""),
    Command("edit-select-palette-range", "Select Palette Range...", ""),
    Command("edit-feather-selection", "Feather Selection...", ""),
    Command("edit-commit", "Commit and Deselect", "Return", "Enter"),
    # Return types a new line while the Text tool types, so placing needs
    # its own key, which the canvas leaves unclaimed.
    Command("edit-place-text", "Place Text", "Ctrl+Return", "Ctrl+Enter"),
    Command("edit-preferences", "Preferences...", "Ctrl+,"),
    Command("view-zoom-in", "Zoom In", "Ctrl++"),
    Command("view-zoom-out", "Zoom Out", "Ctrl+-"),
    Command("view-zoom-actual", "Actual Size", "Ctrl+0"),
    Command("view-zoom-fit", "Fit to Window", "Ctrl+B"),
    Command("view-zoom-to", "Zoom To...", ""),
    Command("view-centre", "Centre Image", ""),
    Command("view-grid", "Pixel Grid", ""),
    # Unbound like the grid: `Ctrl+R` and `Ctrl+Shift+R` are Resize Image and
    # Canvas Size.
    Command("view-rulers", "Rulers", ""),
    Command("view-pixel-aspect", "Aspect-Corrected View", ""),
    Command("view-mirror-h", "Mirror Horizontally", ""),
    Command("view-mirror-v", "Mirror Vertically", ""),
    Command("view-mirror-centre", "Centre Mirror Lines", ""),
    Command("view-tile-none", "None", "", context="Tiling"),
    Command("view-tile-h", "Horizontal", "", context="Tiling"),
    Command("view-tile-v", "Vertical", "", context="Tiling"),
    Command("view-tile-both", "Both", "", context="Tiling"),
    Command("view-tiling", "Show Tile Copies", ""),
    Command("view-tile-no-overpaint", "No Overpainting", ""),
    Command("view-tile-settings", "Tiling Settings...", ""),
    Command("view-frames", "Frame View", ""),
    Command("view-onion-skin", "Onion Skin", ""),
    # The Palette Preview dock's two views. Unbound, like the other view
    # toggles, and here rather than after the frame rows so the View section
    # stays one run; the menu places them after the animation block.
    Command("view-light-preview", "Light Preview", ""),
    Command("view-palette-cycle", "Palette Cycle", ""),
    # Placed in View > Panels, after Show Tool Options. Unbound.
    Command("view-wrap-tool-options", "Wrap Tool Options", ""),
    # Placed in View > Panels, after the dock toggles. Unbound.
    Command("view-open-reference", "Open Reference Image...", ""),
    Command("view-reset-panels", "Reset Panel Layout", ""),
    # Aseprite's keys for the same step. Bare `,` and `.` were free: every
    # other bare key here is a letter, and Preferences holds `Ctrl+,`.
    # The ends of the frame run, without wrapping. Unbound.
    Command("frame-first", "First Frame", ""),
    Command("frame-prev", "Previous Frame", ","),
    Command("frame-next", "Next Frame", "."),
    Command("frame-last", "Last Frame", ""),
    Command("frame-play", "Play Animation", ""),
    # The ten whole-image geometry commands, in the Image menu's own order.
    # `section_of()` titles this whole "image-" prefix "Image" from the prefix
    # alone, with no `SECTION_TITLES` row needed, the same as `image-offsets`
    # just below.
    Command("image-crop", "Crop to Selection", "Ctrl+Shift+X"),
    # Asked for by users. Ctrl+Alt+X pairs it with Crop to Selection's
    # Ctrl+Shift+X and is unclaimed by any other command here.
    Command("image-trim", "Auto-Crop", "Ctrl+Alt+X"),
    Command("image-resize", "Resize Image...", "Ctrl+R"),
    Command("image-canvas-size", "Canvas Size...", "Ctrl+Shift+R"),
    # Ships unbound, like the flips. Named "Offset...", two rows from
    # "Sprite Offsets...", which is an unrelated sense of the word: its status
    # tip is what tells the two apart, so keep that wording specific.
    Command("image-offset", "Offset...", ""),
    Command("image-flip-h", "Flip Horizontal", ""),
    Command("image-flip-v", "Flip Vertical", ""),
    Command("image-rotate-cw", "Rotate 90 Clockwise", "Ctrl+H"),
    Command("image-rotate-ccw", "Rotate 90 Anticlockwise", "Ctrl+G"),
    # Unbound, matching Paint.NET, which has no key for this either.
    Command("image-rotate-180", "Rotate 180", ""),
    # `O` was the Offsets *tool*'s key until the crosshair stopped being a peer
    # tool and became a dialog driving one. The key follows the feature rather
    # than being retired, so the finger memory still lands on the same thing.
    Command("image-offsets", "Sprite Offsets...", "O"),
    # Unbound: Copy then Apply gives a strip selection one origin without
    # opening the dialog, and no key was asked for.
    Command("image-offsets-copy", "Copy Sprite Offsets", ""),
    Command("image-offsets-apply", "Apply Sprite Offsets", ""),
    Command("image-animation-properties", "Animation Properties...", ""),
    Command("image-slice-sheet", "Slice into Layers...", ""),
    Command("image-pack-sheet", "Pack into Sheet...", ""),
    Command("image-make-brightmap", "Make Brightmap...", ""),
    Command("image-statistics", "Image Statistics...", ""),
    Command("image-sprite-check", "Sprite Check...", ""),
    Command("image-color-profile", "Color Profile...", ""),
    # Paint.NET's key for the same command, and unclaimed here.
    Command("image-flatten", "Flatten Image", "Ctrl+Shift+F"),
    Command("layer-visibility", "Toggle Layer Visibility", ""),
    Command("layer-lock", "Toggle Layer Lock", ""),
    Command("layer-rename", "Rename Layer...", ""),
    # Krita's pair. Ctrl+[ and Ctrl+] went to the large tool-size step.
    Command("layer-raise", "Raise Layer", "Ctrl+PgUp"),
    Command("layer-lower", "Lower Layer", "Ctrl+PgDown"),
    # Shift on the raise/lower pair goes all the way to that end of the stack.
    Command("layer-move-top", "Move Layer to Top", "Ctrl+Shift+PgUp"),
    Command("layer-move-bottom", "Move Layer to Bottom", "Ctrl+Shift+PgDown"),
    # Photoshop's select-above/below keys; Home/End for the ends, since a
    # Shift+bracket arrives as another symbol on some keyboard layouts.
    Command("layer-select-above", "Select Layer Above", "Alt+]"),
    Command("layer-select-below", "Select Layer Below", "Alt+["),
    Command("layer-select-top", "Select Top Layer", "Alt+Home"),
    Command("layer-select-bottom", "Select Bottom Layer", "Alt+End"),
    Command("layer-add", "Add Layer", "Ctrl+Shift+N"),
    Command("layer-duplicate", "Duplicate Layer", "Ctrl+Shift+D"),
    Command("layer-delete", "Delete Layer", ""),
    Command("layer-group", "Group Layers", ""),
    Command("layer-ungroup", "Ungroup Layers", ""),
    Command("layer-merge", "Merge Layer Down", _merge_down_default()),
    Command("layer-merge-selected", "Merge Selected Layers", ""),
    Command("layer-alpha-from-layer", "Alpha from Layer...", ""),
    # The per-layer forms of the Image menu's flip, rotate and offset rows.
    # "Layer" in each label is what tells two Flip Horizontal rows apart in
    # the keybind editor. All unbound: the image flips ship unbound too, and
    # the image rotates already hold Ctrl+H and Ctrl+G.
    Command("layer-flip-h", "Flip Layer Horizontal", ""),
    Command("layer-flip-v", "Flip Layer Vertical", ""),
    Command("layer-rotate-cw", "Rotate Layer 90 Clockwise", ""),
    Command("layer-rotate-ccw", "Rotate Layer 90 Anticlockwise", ""),
    Command("layer-rotate-180", "Rotate Layer 180", ""),
    Command("layer-offset", "Offset Layer...", ""),
    Command("layer-import", "Import from File...", ""),
    Command("layer-import-sheet", "Import Sprite Sheet...", ""),
    Command("palette-recolour", "Recolour Entry...", ""),
    Command("palette-primary", "Colour Wheel", ""),
    # `X` is Paint.NET's and Aseprite's, and is free here: the other bare menu
    # keys are Delete, Return and the frame steps' `,` and `.`, and the bare
    # letters the tools take are P, B, E, F, R, D, L, T, G, K, C, S, M, A and O.
    Command("palette-swap", "Swap Colours", "X"),
    Command("palette-to-rgba", "Convert to Truecolour", ""),
    Command("palette-to-indexed", "Convert to Indexed", ""),
    Command("palette-save-as-indexed", "Save Back as Indexed", ""),
    Command("palette-load", "Load Palette...", ""),
    Command("palette-save", "Save Palette As...", ""),
    Command("palette-recolour-many", "Recolour Entries...", ""),
    # All four ship unbound, like every palette command above but Swap Colours.
    # `section_of` splits on the first hyphen, so they land in the Palette
    # section of the keybind editor without it needing to know about them.
    Command("palette-sort-hue", "Sort by Hue", ""),
    Command("palette-sort-luminance", "Sort by Luminance", ""),
    Command("palette-sort-saturation", "Sort by Saturation", ""),
    Command("palette-sort-view", "Sort by Current View Order", ""),
    # The favourites strip's More menu, in its order. All unbound; the window
    # also installs them on itself so a key assigned here works with the menu
    # shut. Add and Remove stay plain buttons with no row.
    Command("favourites-load", "Load Favourites...", ""),
    Command("favourites-save", "Save Favourites As...", ""),
    Command("favourites-import", "Import Colours...", ""),
    Command("favourites-clear", "Clear Favourites", ""),
    # All ship unbound. The rows that run one saved macro each are spliced in
    # directly after these by `commands()`, from whatever `set_macro_rows` was
    # last handed, since the macros on disk change while the program runs.
    Command("macro-record", "Record Macro", ""),
    Command("macro-transfer", "Transfer Steps from History...", ""),
    Command("macro-manage", "Macros...", ""),
    # Unbound. The rows that run one script each are spliced in directly
    # before it by `commands()`, matching the Scripts submenu's order.
    Command("script-folder", "Open Scripts Folder", ""),
    Command("script-console", "Python Console...", ""),
    # All ship unbound but Find Command. Contiguous and in menu order:
    # `_build_keybinds_tab` tracks its section with a running variable, so a
    # non-contiguous Help row would render two "Help" headers with a divider
    # between them.
    Command("help-contents", "Help Contents...", ""),
    Command("help-shortcuts", "Keyboard Shortcuts...", ""),
    Command("help-command-palette", "Find Command...", "Ctrl+Shift+P"),
    Command("help-project-page", "Project Page", ""),
    Command("help-licence", "View Licence...", ""),
    Command("help-diagnostics", "Diagnostics...", ""),
    Command("help-session-log", "Session Log...", ""),
    Command("help-perf-trace", "Perf Trace...", ""),
    Command("help-about", "About daubED", ""),
    # Named document groups. Unbound like most of the table above: `Ctrl+G`
    # is already taken by `view-grid`, and nothing else suggested itself, so
    # the keybind editor is the way to assign one. The two menus that list
    # groups dynamically (Open Group, Add Image to Group) carry no row of
    # their own, the same as Open Recent.
    Command("window-group-new", "New Group...", ""),
    Command("window-group-remove-image", "Remove Image from Group", ""),
    Command("window-group-rename", "Rename Group...", ""),
    Command("window-group-delete", "Delete Group", ""),
    Command("window-group-close", "Close Group", ""),
    Command("window-group-collapse", "Collapse Group", ""),
    # Unbound, and never Escape: a QAction on Escape would take the key
    # before the canvas could cancel a stroke with it.
    Command("window-deselect-images", "Deselect Other Images", ""),
)


#: Default key for an operation with a decided shortcut, mirroring
#: `TOOL_DEFAULT_KEYS`. Every other operation ships unbound until a default
#: is decided by hand the way these were.
OPERATION_DEFAULT_KEYS = {
    "auto_level": "Ctrl+Shift+L",
    "hue_saturation": "Ctrl+Shift+U",
    "brightness_contrast": "Ctrl+Shift+T",
    "black_and_white": "Ctrl+Shift+G",
    "curves": "Ctrl+Shift+M",
    "levels": "Ctrl+L",
    "sepia": "Ctrl+Shift+E",
}


#: The Adjustments menu's own rows, which are not operations. Listed straight
#: before the generated operation rows, whose Adjustments rows come first, so
#: the keybind editor's Adjustments section stays one run. Unbound.
ADJUSTMENTS_COMMANDS: tuple[Command, ...] = (
    Command("adjustments-recolour-wizard", "Recolour Wizard...", ""),
    Command("adjustments-color-lookup", "Color Lookup...", ""),
)

EFFECTS_COMMANDS: tuple[Command, ...] = (
    Command("effects-repeat-last", "Repeat Last Effect", "Ctrl+F"),
    Command("effects-reopen-last", "Reopen Last Effect...", "Ctrl+Alt+F"),
    # After the two repeat commands: the Effects menu pairs those by position.
    Command("effects-style-transfer", "Style Transfer...", ""),
    Command("effects-displace-by-map", "Displace by Map...", ""),
    Command("effects-synthesise-texture", "Synthesise Texture...", ""),
    # Not an effect: it edits the settings the Effect Brush paints with.
    Command("effects-brush-settings", "Effect Brush Settings...", ""),
)


def _operation_commands(menu: str) -> tuple[Command, ...]:
    """A row per registered operation, generated for the same reason
    `_tool_commands` is: a hand-written list can be missing an entry, and the
    missing entry is invisible, since the operation still runs from its menu
    with simply no way to bind it and no row saying so.

    The id is `<menu>-<name>` (`adjustments-hue_saturation`,
    `effects-blur`), which is also what gives it a section: `section_of`
    title-cases the prefix with no `SECTION_TITLES` row needed, the same as
    `image-offsets` above.

    **The operation registry is imported here rather than at module scope**,
    for the same reason `_tool_commands` imports `TOOL_CLASSES` inside itself:
    this module stays importable without pulling in the ops package, and an
    operation filed after this module was first imported still gets a row.
    """
    from daubed.ops import OPERATIONS

    return tuple(
        Command(
            f"{cls.menu}-{name}",
            cls.title,
            OPERATION_DEFAULT_KEYS.get(name, ""),
        )
        for name, cls in OPERATIONS.items()
        if cls.menu == menu
    )


def _tool_commands() -> tuple[Command, ...]:
    """A row per built tool, generated rather than written out.

    A hand-written list is a list that can be missing an entry, and the missing
    entry is invisible: the tool works, it simply has no way to be bound to
    anything and no row saying so. Generating from the same registry the window
    and the Tools panel both read means a tool cannot exist without a keybind
    row, whether or not anyone remembered to add one.

    **The tool registry is imported here rather than at module scope**, so
    this module stays importable without pulling in the tools package. It is
    read on every call for the same reason the three functions below are
    recomputed: a tool filed after this module was first imported still needs
    a row.
    """
    from daubed.tools import TOOL_CLASSES

    return tuple(
        Command(
            f"tool-{name}",
            f"{cls.title} Tool",
            TOOL_DEFAULT_KEYS.get(name, ""),
        )
        for name, cls in TOOL_CLASSES.items()
    )


#: The active tool's size: one unit per press, or the Large tool size step
#: setting's units (Ctrl by default). Written out rather than generated: they act on
#: whichever tool is active rather than selecting one, and brackets are the
#: familiar pair for this in other paint programs. Placed straight after the
#: generated tool rows so the Tools section stays one run.
TOOL_SIZE_COMMANDS: tuple[Command, ...] = (
    Command("tool-size-decrease", "Decrease Tool Size", "["),
    Command("tool-size-increase", "Increase Tool Size", "]"),
    Command("tool-size-decrease-large", "Decrease Tool Size by Step", "Ctrl+["),
    Command("tool-size-increase-large", "Increase Tool Size by Step", "Ctrl+]"),
)


def reserved_tool_names() -> frozenset[str]:
    """The tool names whose generated `tool-<name>` row would repeat a fixed
    row's id, so no tool may take them.

    Read off the fixed rows rather than listed, so a fixed `tool-` row added
    later is reserved with no second list to remember. The tool registry asks
    this when an addon files a tool, since a duplicate id here leaves one of
    the two commands unbindable with nothing saying why.
    """
    prefix = "tool-"
    return frozenset(
        command.id[len(prefix):]
        for command in _MENU_COMMANDS + TOOL_SIZE_COMMANDS
        if command.id.startswith(prefix)
    )


#: The id prefix of a row that runs one saved macro. `run-` keeps a macro
#: whose file stem is `record` or `manage` off the two fixed Macros rows.
MACRO_RUN_PREFIX = "macro-run-"

#: `(file stem, title)` per saved macro, in the order the Macros menu lists
#: them. Plain pairs rather than `Macro` objects, so this module never
#: imports `ops`. Replaced wholesale by `set_macro_rows`.
_MACRO_ROWS: tuple[tuple[str, str], ...] = ()


def macro_command_id(name: str) -> str:
    """The command id of the row that runs the macro stemmed `name`.

    Keyed on the stem rather than the title: a rename keeps the file, so it
    keeps the binding with no migration.
    """
    return f"{MACRO_RUN_PREFIX}{name}"


def set_macro_rows(rows) -> None:
    """Make `rows`, `(file stem, title)` pairs, the macros `commands()` lists.

    The window calls this whenever it rereads the macros directory, in the
    same pass that gives each macro its action, so a row never exists here
    without an action behind it.
    """
    global _MACRO_ROWS
    _MACRO_ROWS = tuple((str(name), str(title)) for name, title in rows)


def _macro_commands() -> tuple[Command, ...]:
    """A row per saved macro, unbound, labelled with its title. Nothing here
    knows which keys a user has already spent, so no macro ships with one."""
    return tuple(Command(macro_command_id(name), title, "") for name, title in _MACRO_ROWS)


RECIPE_RUN_PREFIX = "recipe-run-"
_RECIPE_ROWS: tuple[tuple[str, str], ...] = ()


def recipe_command_id(name: str) -> str:
    """Key the recipe on its file stem, so retitling it keeps its binding."""
    return f"{RECIPE_RUN_PREFIX}{name}"


def set_recipe_rows(rows) -> None:
    """Replace the saved recipe rows with the window's (stem, title) pairs."""
    global _RECIPE_ROWS
    _RECIPE_ROWS = tuple(rows)


#: The id prefix of a row that runs one script. `run-` keeps a script named
#: `folder.py` off the fixed Open Scripts Folder row.
SCRIPT_RUN_PREFIX = "script-run-"

#: `(file stem, title)` per script, in the order the Scripts submenu lists
#: them. Replaced wholesale by `set_script_rows`, as the macro rows are.
_SCRIPT_ROWS: tuple[tuple[str, str], ...] = ()


def script_command_id(name: str) -> str:
    """The command id of the row that runs the script stemmed `name`."""
    return f"{SCRIPT_RUN_PREFIX}{name}"


def set_script_rows(rows) -> None:
    """Make `rows`, `(file stem, title)` pairs, the scripts `commands()`
    lists. The window calls this in the same pass that gives each script its
    action, so a row never exists here without an action behind it."""
    global _SCRIPT_ROWS
    _SCRIPT_ROWS = tuple((str(name), str(title)) for name, title in rows)


def _script_commands() -> tuple[Command, ...]:
    """A row per script, unbound, labelled with its title."""
    return tuple(Command(script_command_id(name), title, "") for name, title in _SCRIPT_ROWS)


#: The id prefix of a row an addon's window hook added to the Addons menu.
ADDON_ROW_PREFIX = "addon-"

#: `(command id, label)` per Addons menu row, in the order they were added.
#: Replaced wholesale by `set_addon_rows`, the same arrangement as the macros.
_ADDON_ROWS: tuple[tuple[str, str], ...] = ()


def addon_command_id(name: str) -> str:
    """The command id of the Addons menu row an addon named `name`."""
    return f"{ADDON_ROW_PREFIX}{name}"


def set_addon_rows(rows) -> None:
    """Make `rows`, `(command id, label)` pairs, the addon rows `commands()`
    lists. The window calls this in the same pass that builds each row's
    action, so a row never exists here without an action behind it."""
    global _ADDON_ROWS
    _ADDON_ROWS = tuple((str(command_id), str(label)) for command_id, label in rows)


def _addon_commands() -> tuple[Command, ...]:
    """A row per Addons menu action, unbound: no addon ships a default key,
    since nothing here knows which keys the user has already spent."""
    return tuple(Command(command_id, label, "") for command_id, label in _ADDON_ROWS)


#: Where the macro rows go: straight after the Macros menu's own rows. The
#: keybind editor tracks its section with a running variable, so rows
#: appended at the end would render a second "Macros" header.
_MACRO_SPLICE = next(
    index for index, command in enumerate(_MENU_COMMANDS) if command.id == "macro-manage"
) + 1

#: Where the script rows go: straight before Open Scripts Folder, so the
#: Scripts section is one run, in the submenu's own order.
_SCRIPT_SPLICE = next(
    index for index, command in enumerate(_MENU_COMMANDS) if command.id == "script-folder"
)


def commands() -> tuple[Command, ...]:
    """Every command in the program. The one table the editor walks.

    **A function rather than a constant, and deliberately uncached.** As a
    constant this was a snapshot taken at import, so a tool filed afterwards
    had no keybind row at all: the tool worked, and there was simply no way to
    bind it and nothing saying so. Rebuilding costs one pass over a table of
    around fifty rows, twice per keybind-editor interaction, against which a
    cache keyed on anything buys nothing measurable and adds a way for the
    table to be wrong. It also keeps the two functions below honest: they walk
    *this* function, so a test that substitutes it sees the substitution
    everywhere rather than in one of three places.
    """
    return (
        _MENU_COMMANDS[:_MACRO_SPLICE]
        + _macro_commands()
        + _MENU_COMMANDS[_MACRO_SPLICE:_SCRIPT_SPLICE]
        + _script_commands()
        + _MENU_COMMANDS[_SCRIPT_SPLICE:]
        + _tool_commands()
        + TOOL_SIZE_COMMANDS
        + ADJUSTMENTS_COMMANDS
        + tuple(Command(recipe_command_id(name), title, "") for name, title in _RECIPE_ROWS)
        + _operation_commands("adjustments")
        + EFFECTS_COMMANDS
        + _operation_commands("effects")
        + _addon_commands()
    )


def by_id() -> dict[str, Command]:
    """Id to command, for lookup without a scan."""
    return {command.id: command for command in commands()}


def defaults() -> Bindings:
    """Id to the two independent slots it ships with."""
    return {command.id: (command.default, command.secondary) for command in commands()}


def default_for(command_id: str) -> tuple[str, str]:
    """The shipped primary and secondary slots for `command_id`.

    Raises rather than returning `""` for an unknown id: every caller here has
    a command it believes exists, and a silent empty string would show up as a
    key that mysteriously does nothing rather than as a typo.
    """
    command = by_id()[command_id]
    return command.default, command.secondary


def resolve(
    primary_overrides: dict[str, str] | None,
    secondary_overrides: dict[str, str] | None,
) -> tuple[Bindings, list[tuple[str, int, str, str, int]]]:
    """The defaults, with the user's overrides applied.

    An override for an id no command answers to is dropped here, and that is
    the opposite of what `prune_to_overrides` does with the same entry. The
    asymmetry is deliberate and each half needs the other.

    What this builds is the *live* table: the one `conflicts_with` searches and
    the one the window hands to Qt. A binding nothing can currently activate
    has to be invisible in it, or a stored `S` for something absent reports a
    phantom clash against the selection cycle and refuses the user a key no
    action is holding. Storage is a different question with a different
    answer, because there the entry is the user's setting for something they
    have merely not loaded, so it is kept rather than erased. The two only
    coexist because a preserved binding never reaches this table.

    An override to `""` is honoured, and means the user deliberately unbound
    the command, which is why this cannot merge by truthiness.

    Overrides win over defaults, primary slots before secondary slots and
    registry order within each. A clash is suppressed only in this live table;
    the returned notices name both slots and storage is never changed here.
    A duplicate of the same row's other default slot needs no notice.
    """
    shipped = defaults()
    overrides = (primary_overrides or {}, secondary_overrides or {})
    resolved: Bindings = {cid: ("", "") for cid in shipped}
    suppressed = []
    for overridden in (True, False):
        for slot in range(SLOTS):
            for cid, pair in shipped.items():
                stored = overrides[slot].get(cid)
                is_override = isinstance(stored, str)
                if is_override != overridden:
                    continue
                sequence = stored if is_override else pair[slot]
                candidate = list(resolved[cid])
                candidate[slot] = sequence
                holder = conflicts_with(cid, tuple(candidate), resolved)
                if holder is not None:
                    if holder[0] == cid:
                        holder = cid, 1 - slot
                    if is_override or holder[0] != cid:
                        suppressed.append((cid, slot, sequence, *holder))
                    continue
                resolved[cid] = tuple(candidate)
    return resolved, suppressed


def prune_to_overrides(bindings: dict[str, str], slot: int) -> dict[str, str]:
    """Drop everything that matches its default, leaving only what differs.

    This is what keeps stored config an override set rather than a full table.
    Called before writing, so that a user who resets a binding stops carrying
    an entry for it at all and picks up any later change to that default.

    **A binding for an id this build has no command for is kept verbatim**,
    since there is no default to compare it against and no way to tell a
    command that is gone from one that is merely not loaded this session.
    Guessing "gone" is the expensive guess: it means one edit to an unrelated
    key silently discards every binding the user ever set for anything absent,
    and nothing reports it. Guessing "absent" costs one line in a file. See
    `resolve`, which drops the same entry on purpose, for why the two answers
    do not contradict each other.

    Whoever calls this has to hand over a dict the entry is still in.
    `resolve`'s output is not one, so a caller reading the live table instead
    of the stored one erases the entry before this ever sees it.

    The shipped table is read once into a local: `defaults()` rebuilds on
    every call, so reading it inside the comprehension would rebuild it twice
    per entry.
    """
    shipped = defaults()
    return {
        command_id: sequence
        for command_id, sequence in bindings.items()
        if command_id not in shipped or sequence != shipped[command_id][slot]
    }


def section_of(command_id: str) -> str:
    """The section title a command's row belongs under."""
    prefix = command_id.split("-", 1)[0]
    return SECTION_TITLES.get(prefix, prefix.title())


def conflicts_with(
    command_id: str, pair: tuple[str, str], bindings: Bindings
) -> tuple[str, int] | None:
    """The `(id, slot)` holding a key in `pair`, or None if both are free.

    Conflict detection exists because of what Qt does without it: two enabled
    actions sharing a sequence produce an ambiguous shortcut, and Qt activates
    **neither**, with no error anywhere. The user sets a key, presses it, and
    nothing happens: the worst failure a keybind editor can produce, and a
    silent one.

    An empty sequence never conflicts: any number of commands may be unbound.

    Two members of one `CYCLE_GROUPS` entry are the single exception, and it is
    an exception this function *understands* rather than a relaxation of it:
    they share the sequence on purpose, and the window gives it to one carrier
    action rather than to each of them, so there is still exactly one enabled
    action holding it. Anything else (a tool against a non-tool, or two tools
    in different groups) still clashes, because a non-member is in no group.
    """
    if pair[0] and pair[1] and _same_sequence(pair[0], pair[1]):
        return command_id, PRIMARY
    group = GROUP_OF.get(command_id)
    for other_id, other in bindings.items():
        if other_id == command_id:
            continue
        if group is not None and other_id in group:
            continue
        for slot, sequence in enumerate(other):
            if sequence and any(_same_sequence(sequence, key) for key in bound_keys(pair)):
                return other_id, slot
    return None


def cycle_classes(bindings: Bindings) -> dict[int, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Per group, the sets of members that currently share one sequence.

    A group is a declared membership list; a *class* is the part of it that
    actually resolves to the same key right now, which is what decides whether
    a carrier exists. Rebinding one member away takes it out of its class and
    gives it its own shortcut back; unbinding the group and putting the key on
    one member alone is a supported way to opt out with no code change.

    **Keyed by group index, not by sequence.** Keying by sequence looks natural
    with one group and would merge two of them the moment a hand-edited config
    put both on the same key, producing exactly the cross-group cycling this
    design forbids.

    **Several classes per group is a reachable state, not a pathology.** Moving
    two of four members to another key one row at a time leaves two classes on
    two keys, and each needs its own carrier. Collapsing them to one would
    hand the other class's key back to its member actions, and two enabled
    actions sharing a sequence is the ambiguity Qt resolves by activating
    neither. Classes come back in declared order, ordered by their first
    member, so a given class keeps its position while the edits around it move.

    A lone member is not a class: it has no one to cycle with, so it keeps its
    own shortcut.
    """
    classes = {}
    for index, group in enumerate(CYCLE_GROUPS):
        shared = []
        seen = []
        for member in group:
            for sequence in bound_keys(bindings.get(member, ("", ""))):
                if any(_same_sequence(sequence, key) for key in seen):
                    continue
                seen.append(sequence)
                members = tuple(
                    other for other in group
                    if any(_same_sequence(key, sequence)
                           for key in bound_keys(bindings.get(other, ("", ""))))
                )
                if len(members) > 1:
                    shared.append((sequence, members))
        if shared:
            classes[index] = tuple(shared)
    return classes


class ShortcutRow(NamedTuple):
    """One row of a rendered shortcuts view: a command, its resolved key, and
    who else currently shares it.

    `label` is the command's `listed_label`, not its menu text. `sequences`
    preserves both slots, including empty ones. Each cycle hint names the
    sequence its partners actually share, never the row as a whole.
    """

    id: str
    label: str
    sequences: tuple[str, str]
    cycles_with: tuple[tuple[str, tuple[str, ...]], ...]


class ShortcutSection(NamedTuple):
    """One section of a rendered shortcuts view: a title and its rows, in
    registry order."""

    title: str
    rows: tuple[ShortcutRow, ...]


def short_label(command_id: str) -> str:
    """A command's name for a list of its cycle partners.

    `" Tool"` is dropped because the hint sits on a Tools row and repeating
    the word four times across one line is noise, not information.

    Moved here from `settings_dialog._short_label`, whose only two references
    were its own definition and the one call site now updated: a second copy
    is exactly what this move exists to prevent.
    """
    label = by_id()[command_id].listed_label
    return label[: -len(" Tool")] if label.endswith(" Tool") else label


def cycle_hint(row: ShortcutRow) -> str:
    """`"S cycles with Lasso, ..."` for each key the row shares, `"; "`-joined,
    or `""` for a row that shares none."""
    return "; ".join(
        f"{key} cycles with " + ", ".join(short_label(other) for other in others)
        for key, others in row.cycles_with
    )


#: Both filter boxes' placeholder, shared so they describe the same rule.
FILTER_PLACEHOLDER = "Filter by command, section or key"


def filter_matches(text: str, *fields: str) -> bool:
    """The one matching rule behind every shortcut filter box.

    Case-insensitive substring over any field, blank or whitespace text
    matching everything. Help > Keyboard Shortcuts and the Preferences
    Keybinds tab both call this, so the same text narrows both to the same
    commands.
    """
    needle = text.strip().lower()
    return not needle or any(needle in field.lower() for field in fields)


def row_matches(text: str, section_title: str, row: ShortcutRow) -> bool:
    """Whether a command row survives a filter: its section, its name, the
    names it cycles with, and its current keys (`"Unbound"` when it has none)."""
    return filter_matches(
        text,
        section_title,
        row.label,
        cycle_hint(row),
        describe_keys(row.sequences) or "Unbound",
    )


def cycle_partners(bindings: Bindings) -> dict[str, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Command id to the ids of the other members currently sharing its key.

    Folded from `cycle_classes`, which already answers "who actually shares a
    key right now" rather than "who is declared to be in the same group": a
    member rebound away has left its class and cycles with nobody.

    **Returns ids, not labels.** `main_window._cycle_partners` maps them to
    `TOOL_CLASSES[...].title` and the settings dialog maps them through
    `short_label`; forcing one label convention on both here is what would
    make this a bad extraction.
    """
    partners = {}
    for group_classes in cycle_classes(bindings).values():
        for sequence, members in group_classes:
            for command_id in members:
                partners.setdefault(command_id, []).append(
                    (sequence, tuple(other for other in members if other != command_id))
                )
    return {cid: tuple(classes) for cid, classes in partners.items()}


def shortcut_rows(bindings: Bindings) -> tuple[ShortcutSection, ...]:
    """The full command list as sections of rows, in registry order.

    Grouped into a dict keyed by a section's *first appearance* rather than
    tracked with a running "current section" variable the way
    `settings_dialog._build_keybinds_tab` does: that shape compares a row's
    section only against the row immediately before it, so it would render a
    second header of the same title the moment a section's rows are ever
    non-contiguous. Nothing in `commands()` scatters a section like that
    today, but this does not depend on that staying true.

    **Reads only `bindings`, never a `QAction`.** A tool sharing a cycle key
    does not carry it on its own action, only on the separately-built carrier
    action `main_window._rebuild_tool_shortcuts` builds
    (`main_window._show_tool_keys_in_panel` documents the same trap). Building
    this from `action.shortcut()` instead would silently report the four
    selection tools and the two Move tools as unbound, and the failure would
    be invisible because the key itself still works. This module has no
    notion of a `QAction` at all, which is what makes that mistake structurally
    hard to make here rather than merely avoided by discipline.
    """
    partners = cycle_partners(bindings)
    sections: dict[str, list[ShortcutRow]] = {}
    for command in commands():
        title = section_of(command.id)
        sections.setdefault(title, []).append(
            ShortcutRow(
                id=command.id,
                label=command.listed_label,
                sequences=bindings.get(command.id, ("", "")),
                cycles_with=partners.get(command.id, ()),
            )
        )
    return tuple(
        ShortcutSection(title, tuple(rows)) for title, rows in sections.items()
    )


def _same_sequence(left: str, right: str) -> bool:
    """Whether two sequence strings bind the same keys.

    Compared case-insensitively on the text rather than through Qt, to keep
    this module Qt-free. The strings being compared are both produced by
    `QKeySequence.toString()` or written as literals in this file, so they are
    already in Qt's own spelling. This only has to absorb the difference
    between `"ctrl+p"` and `"Ctrl+P"` that a hand-edited config can introduce.
    """
    return left.strip().lower() == right.strip().lower()
