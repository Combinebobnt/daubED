"""The settings dialog: key bindings, and the preferences that had storage but
never had a control.

**The first QDialog in the program.** Everything before this was chrome on the
main window, which is why the density harness measures bands there and has
nothing to say about this file: a dialog is a separate top-level window and
contributes nothing to the main window's minimum size. It also has to state its
own size, because **a `QScrollArea` caps its parent's size hint** - left to the
layout, this dialog asked for the scroll area's flattened height and opened
showing three keybind rows of thirty-two.

**The same fact runs the other way, and it is what a new tab gets wrong.** A
tab *without* a scroll area sets a floor under the whole dialog, because a
tab's minimum height becomes the dialog's, and a `resize` below that floor is
ignored with no complaint. So an oversized unscrolled page does not overflow or
scroll - it silently enlarges the dialog for every other page, and squeezes its
own word-wrapped labels down to about a line each, clipping their text
mid-glyph. General did exactly that: it opened this dialog 190px taller than
the size it declared, for its whole life, while cutting six of its own notes in
half. Give a new tab a scroll area unless its content is genuinely small.

**Applied live, with a Close button and no OK or Cancel.** There is no
half-applied state to confirm or throw away: changing a binding persists,
applies and reports in one step, and `Default` works by driving the same widget
an edit would, so the reset path and the edit path cannot disagree about what
happened.

**Unbinding a command is allowed**, including this dialog's own `Preferences`
shortcut. That is a deliberate consequence of letting a user clear any key:
refusing to let one command be unbound would be a special case that has to be
explained everywhere, and the menu item still opens this dialog, so the setting
is always recoverable.

What a live editor needs on top of that is **conflict detection**. Qt makes
two enabled actions sharing a sequence activate
neither, silently. So without a refusal here, the editor's whole job can
produce a program where a key the user just set does nothing at all, with no
error anywhere to explain it.
"""

from __future__ import annotations

import html
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed import theme_store
from daubed.core.options import ColourOption, IndexOption
from daubed.tools.base import BoolOption, ChoiceOption
from daubed.tools.frame import SHIFT_ASPECT_OPTION
from daubed.ui import command_registry, icons, settings_transfer, themes
from daubed.ui.colour_dialog import ask_colour
from daubed.ui.colours_panel import parse_hex_input
from daubed.ui.document_strip import MAX_THUMBNAIL_BOX, MIN_THUMBNAIL_BOX
from daubed.ui.layers_panel import MAX_THUMBNAIL_BOX as MAX_LAYER_THUMBNAIL_BOX
from daubed.ui.layers_panel import MIN_THUMBNAIL_BOX as MIN_LAYER_THUMBNAIL_BOX
from daubed.ui.layers_panel import THUMBNAILS_OFF as LAYER_THUMBNAILS_OFF
from daubed.ui.option_fields import (
    OptionCheckBox,
    OptionSpinBox,
    _combo_for,
    field_for_option,
)
from daubed.ui.settings import (
    COLOUR_READOUT_MODES,
    CONSTRAIN_MODIFIERS,
    DEFAULT_CONSTRAIN_MODIFIER,
    DEFAULT_WHEEL_BINDINGS,
    LEVELS_GAMMA_NUMBERINGS,
    MAX_FAVOURITE_COLUMNS,
    MAX_FAVOURITE_ROWS,
    MAX_ONION_COUNT,
    MAX_ONION_OPACITY,
    MAX_RECENT_LIMIT,
    MAX_TOOL_SIZE_STEP,
    MIN_FAVOURITE_COLUMNS,
    MIN_FAVOURITE_ROWS,
    MIN_ONION_COUNT,
    MIN_ONION_OPACITY,
    MIN_RECENT_LIMIT,
    MIN_TOOL_SIZE_STEP,
    OPEN_TAGGED_PROFILE_MODES,
    OPEN_ZOOM_MODES,
    TOOL_ICON_SIZES,
    WHEEL_ACTIONS,
    ZOOM_INTERPOLATION_MODES,
)
from daubed.ui.theme_editor import edit_theme, paint_swatch_button
from daubed.ui.theme_grid import ThemeGrid

#: Tool option kinds the Tools tab builds and wires through `field_for_option`.
_SHARED_BUILDER_OPTIONS = (ColourOption, IndexOption)

#: One word per step in `TOOL_ICON_SIZES`, positionally. Words rather than
#: pixel counts alone because "Small" is what a reader is choosing between;
#: the pixel count follows in the item text for anyone who wants it.
TOOL_ICON_SIZE_LABELS = ("Small", "Medium", "Large")

#: The words each `OPEN_TAGGED_PROFILE_MODES` entry is offered as.
OPEN_TAGGED_PROFILE_LABELS = {
    "keep": "Keep their colours as stored",
    "convert": "Convert truecolour images to sRGB",
}

#: Why the HiDPI row is disabled, shown as its note and its tooltip. It has had
#: a storage key and a default since the settings layer was built, and nothing
#: reads it yet, so a live control would advertise a preference the program
#: does not honour, which is the one thing this project's chrome never does.
HIDPI_UNBUILT = (
    "Not available yet: it stays on automatic until it can be tested on a "
    "HiDPI display."
)

#: The HiDPI modes the storage contract allows, shown so the setting's shape is
#: visible even while the control is disabled.
HIDPI_MODES = ("auto", "on", "off")

#: How far a preference that only means something under another one is inset,
#: in pixels. A plain spacer rather than a group box: the nesting is one level
#: deep and a box around a single checkbox reads as heavier than the
#: relationship it describes.
INDENT = 20

#: Shown on the wash swatch when the wash is off.
NO_WASH_TEXT = "None"

#: What each Levels gamma numbering is called in the General tab.
LEVELS_GAMMA_LABELS = {
    "paintnet": "Above 1 darkens (as in Paint.NET)",
    "photoshop": "Above 1 brightens (as in Photoshop and GIMP)",
}

#: What each wheel action is called in the Keybinds tab. UI text, so it lives
#: here rather than beside the storage keys in `settings`.
WHEEL_ACTION_LABELS = {
    "scroll-vertical": "Scroll vertically",
    "zoom": "Zoom",
    "scroll-horizontal": "Scroll horizontally",
    "tool-size": "Adjust tool size",
}

#: The Keybinds tab's wheel rows, in display order, keyed by modifier slot.
WHEEL_SLOT_LABELS = {
    "plain": "Wheel",
    "ctrl": "Ctrl + Wheel",
    "shift": "Shift + Wheel",
    "alt": "Alt + Wheel",
}

#: The heading over the wheel rows.
WHEEL_SECTION_TITLE = "Mouse wheel"

#: The heading over the modifier rows, which sit under the wheel's.
MODIFIER_SECTION_TITLE = "Drawing modifiers"
CONSTRAIN_ROW_LABEL = "Constrain"
CONSTRAIN_TOOLTIP = (
    "Held while dragging: squares a shape or selection, snaps a line to "
    "15-degree steps and a gradient to 45, keeps a resize's proportions and "
    "snaps a rotation. The key keeps its other roles: as Ctrl it also adds to "
    "a selection and deletes a line node pressed with it; as Alt it also "
    "subtracts from a selection and moves a curve handle alone."
)

#: The dialog's default size, in pixels.
#:
#: **Stated rather than left to the layout, because a `QScrollArea` caps its
#: parent's size hint.** The Keybinds grid is about 1258px tall, the scroll area
#: exists precisely so that does not become the dialog's height, and the
#: consequence was a dialog that asked for 220px and opened showing **three**
#: rows of thirty-two.
#:
#: **Shrunk from 640 to 400 on the user's instruction after testing, then set
#: to 590 once that 400 turned out never to have taken effect.** Worth the
#: paragraph rather than a silent edit, because the intervening build looked
#: fine and was not: the General tab's word-wrapped notes gave it a 500px
#: minimum, a tab's minimum floors the dialog's, and a `resize` below that
#: floor is ignored without complaint. So the dialog asked for 400 and opened
#: at 590 for its whole life, and the "9 rows" this comment used to report as
#: measured was arithmetic against a size the program never used. The real
#: figure at 590 is 16. Wrapping General in its own scroll area is what removed
#: the floor; 590 is then declared deliberately, so the number the dialog has
#: always opened at is finally the number it asks for.
#:
#: A tab is scrolled to keep its own content reachable, but the effect that
#: matters here is on everything *else*: an unscrolled tab silently sets the
#: floor for every other page in the dialog. Appearance was left unscrolled
#: while its minimum was 70px; it had grown to 458px by the time the onion
#: skin settings arrived, and is scrolled now for the same reason as General.
#:
#: Raw pixels, matching the main window's own default: font-height units are
#: used in this program for dock widths, where several docks have to reconcile a
#: shared column, and a top-level window has nothing to reconcile with. Wide
#: enough for the Theme page's grid with no horizontal scrollbar
#: (measured offscreen with the themed 11pt font: a 716px page plus 42px of
#: dialog, tab and scroll chrome, with 22px spare for a platform's wider text), which
#: also covers the keybind grid's 519px, and shorter than the window it
#: configures.
DEFAULT_DIALOG_SIZE = (780, 590)

#: How many skipped items an import summary lists, and how many unreadable
#: files the folder note's tooltip does. Each is one line, and a file can
#: hold thousands of bad keys.
MAX_THEME_LINES = 10


def _capped_lines(lines) -> list[str]:
    """`lines`, cut to `MAX_THEME_LINES` and saying how many were left off."""
    lines = list(lines)
    if len(lines) <= MAX_THEME_LINES:
        return lines
    return [*lines[:MAX_THEME_LINES], f"... and {len(lines) - MAX_THEME_LINES} more"]


def _plain_box(parent, icon, title: str, text: str, buttons) -> QMessageBox:
    """A message box showing `text` as plain text. `QMessageBox` otherwise
    guesses rich text, and these quote strings out of a file."""
    box = QMessageBox(icon, title, text, buttons, parent)
    box.setTextFormat(Qt.PlainText)
    return box


def choose_import_file(parent) -> str:
    """The theme file chosen to import, or an empty string on Cancel."""
    path, _filter = QFileDialog.getOpenFileName(
        parent, "Import theme", "", "daubED themes (*.json);;All files (*)"
    )
    return path


def choose_export_path(parent, default_name: str) -> str:
    """Where to export the theme, or an empty string on Cancel."""
    path, _filter = QFileDialog.getSaveFileName(
        parent,
        "Export theme",
        default_name,
        f"daubED themes (*{theme_store.EXPORT_SUFFIX});;All files (*)",
    )
    return path


def ask_theme_import(parent, text: str) -> bool:
    """Whether to import, having shown what the import will do."""
    box = _plain_box(
        parent,
        QMessageBox.Question,
        "Import theme",
        text,
        QMessageBox.Ok | QMessageBox.Cancel,
    )
    box.button(QMessageBox.Ok).setText("Import")
    box.setDefaultButton(QMessageBox.Cancel)
    return box.exec_() == QMessageBox.Ok


def confirm_remove(parent, label: str) -> bool:
    """Whether to remove the imported theme `label`. Its file is deleted."""
    box = _plain_box(
        parent,
        QMessageBox.Question,
        "Remove theme",
        f'Remove the theme "{label}"? Its file is deleted.',
        QMessageBox.Yes | QMessageBox.Cancel,
    )
    box.setDefaultButton(QMessageBox.Cancel)
    return box.exec_() == QMessageBox.Yes


def confirm_replace_theme(parent, label: str) -> bool:
    """Whether a theme saved from the editor may replace the imported theme
    `label`, a different one that already has its name."""
    box = _plain_box(
        parent,
        QMessageBox.Question,
        "Replace theme",
        f'Replace the theme "{label}"?',
        QMessageBox.Ok | QMessageBox.Cancel,
    )
    box.button(QMessageBox.Ok).setText("Replace")
    box.setDefaultButton(QMessageBox.Cancel)
    return box.exec_() == QMessageBox.Ok


TOOLS_RESET_TITLE = "Reset all tool defaults?"
TOOLS_RESET_TEXT = (
    "Reset option defaults for all available tools, the shared selection-mode "
    "default, the startup tool, the large tool size step and what the "
    "Constrain key keeps on a resize handle to their shipped defaults?\n\n"
    "Current options for tools used this session reset immediately. The startup "
    "tool changes next launch. This cannot be undone. Other preferences and key "
    "bindings are not changed."
)
KEYBINDS_RESET_TITLE = "Reset all key, wheel and modifier bindings?"
KEYBINDS_RESET_TEXT = (
    "Reset keyboard shortcuts for all available commands, every mouse-wheel "
    "binding and the Constrain key to their shipped defaults? Commands include "
    "tools, macros, scripts and addons; commands with no default shortcut "
    "become unbound.\n\n"
    "Custom bindings are replaced immediately and cannot be undone. Tool "
    "defaults and other preferences are not changed."
)


def confirm_bulk_reset(parent, title: str, text: str) -> bool:
    """Whether to go ahead with a Reset All, which discards customizations at
    once with no undo. Only the Reset button answers yes: Cancel, Escape,
    closing the box and any other result all leave everything as it was."""
    box = _plain_box(
        parent,
        QMessageBox.Question,
        title,
        text,
        QMessageBox.Reset | QMessageBox.Cancel,
    )
    box.setDefaultButton(QMessageBox.Cancel)
    box.setEscapeButton(QMessageBox.Cancel)
    return box.exec_() == QMessageBox.Reset


def show_error(parent, text: str) -> None:
    """An OK-only box for a theme file that could not be used or written."""
    _plain_box(parent, QMessageBox.Warning, "Theme", text, QMessageBox.Ok).exec_()


def _import_summary(file, replaces: bool) -> str:
    """What importing `file` will do: its name, what it replaces, what was
    filled, what was skipped, and any text it makes hard to read."""
    label = themes.display_name(file.name)
    paragraphs = [f'Import the theme "{label}"?']
    if replaces:
        paragraphs.append("This replaces the imported theme of that name.")
    filled = themes.filled_keys(file)
    if filled:
        source = themes.fallback_theme(file.colours[theme_store.REQUIRED_COLOUR]).label
        paragraphs.append(f"Not in the file, taken from {source}: {', '.join(filled)}.")
    if file.problems:
        paragraphs.append("\n".join(["Skipped:", *_capped_lines(file.problems)]))
    notes = themes.low_contrast_notes(themes.theme_from_file(file))
    if notes:
        paragraphs.append(
            "\n".join(["Text may be hard to read, under 3:1 contrast:", *notes])
        )
    return "\n\n".join(paragraphs)


SETTINGS_FILE_FILTER = (
    f"daubED settings (*{settings_transfer.EXPORT_SUFFIX});;All files (*)"
)
#: Why both Settings file buttons are greyed on a window built without a store.
NO_SETTINGS_STORE = "No settings store is in use, so there is nothing to export or import."


def choose_settings_import_file(parent) -> str:
    """The settings file chosen to import, or an empty string on Cancel."""
    path, _filter = QFileDialog.getOpenFileName(
        parent, "Import settings", "", SETTINGS_FILE_FILTER
    )
    return path


def choose_settings_export_path(parent, default_name: str) -> str:
    """Where to export the settings, or an empty string on Cancel."""
    path, _filter = QFileDialog.getSaveFileName(
        parent, "Export settings", default_name, SETTINGS_FILE_FILTER
    )
    return path


def show_settings_error(parent, text: str) -> None:
    """An OK-only box for a settings file that could not be read, written or
    fully imported."""
    _plain_box(parent, QMessageBox.Warning, "Settings", text, QMessageBox.Ok).exec_()


def _change_lines(section) -> list[str]:
    lines = [
        f"{change.label}: {change.old} -> {change.new}"
        + (" (default)" if change.to_default else "")
        for change in section.changes
    ]
    return _capped_lines(lines) + list(section.notes)


def settings_import_details(plan) -> str:
    """The summary's list: each section's changes, what is stored without
    being applied, then what the file held that could not be used."""
    paragraphs = []
    for section in plan.sections.values():
        lines = _change_lines(section)
        if section.refused:
            lines = [section.refused]
        paragraphs.append("\n".join([section.title, *(f"  {line}" for line in lines)]))
    if plan.file.problems:
        paragraphs.append(
            "\n".join(["Skipped", *(f"  {line}" for line in _capped_lines(plan.file.problems))])
        )
    return "\n\n".join(paragraphs)


class SettingsImportDialog(QDialog):
    """What importing a settings file will change, with a checkbox per section
    it holds, and Import or Cancel.

    A `QDialog` rather than a `QMessageBox` because of the checkboxes. Every
    piece of text is plain, since it quotes a file. Cancel is the default and
    Escape button: Import changes many settings at once, so only an explicit
    press goes ahead. A section with nothing to change, or one that cannot be
    imported, is listed with its box greyed, and Import stays greyed until a
    box with something to change is ticked."""

    def __init__(self, parent, plan) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import settings")
        self._plan = plan
        layout = QVBoxLayout(self)

        file = plan.file
        heading = f'Import settings from "{file.path.name}"?'
        if file.exported_by:
            version = file.exported_by[: theme_store.MAX_ECHO_LENGTH]
            heading += f"\nExported by daubED {version}."
        self.heading = QLabel(heading)
        self.heading.setTextFormat(Qt.PlainText)
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        layout.addWidget(
            self._plain_label(
                "Each ticked section replaces yours: a setting the file leaves "
                "out goes back to its default. Unticked sections stay as they are."
            )
        )

        self.section_boxes: dict[str, QCheckBox] = {}
        for name, section in plan.sections.items():
            box = QCheckBox(section.count_line())
            box.setEnabled(section.has_effect)
            box.setChecked(section.has_effect)
            if section.refused:
                box.setToolTip(section.refused)
            box.toggled.connect(self._sync_import_button)
            self.section_boxes[name] = box
            layout.addWidget(box)

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlainText(settings_import_details(plan))
        layout.addWidget(self.details)

        layout.addWidget(
            self._plain_label(
                "Your current settings are saved to a backup file first, in "
                f"{settings_transfer.backup_root()}. Importing that file puts back your "
                "preferences and favourites, and the defaults and key bindings of what "
                "is installed here. A theme this import adds stays in the Custom row."
            )
        )

        buttons = QDialogButtonBox()
        self.import_button = buttons.addButton("Import", QDialogButtonBox.AcceptRole)
        self.cancel_button = buttons.addButton(QDialogButtonBox.Cancel)
        self.import_button.setAutoDefault(False)
        self.cancel_button.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sync_import_button()

    @staticmethod
    def _plain_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        return label

    def _sync_import_button(self) -> None:
        self.import_button.setEnabled(bool(self.chosen()))

    def chosen(self) -> set[str]:
        """The ticked sections that have something to change."""
        return {
            name
            for name, box in self.section_boxes.items()
            if box.isChecked() and box.isEnabled()
        }


def ask_settings_import(parent, plan) -> set[str] | None:
    """The sections to import, having shown what importing them does, or
    None on Cancel, Escape or closing the summary."""
    dialog = SettingsImportDialog(parent, plan)
    try:
        if dialog.exec_() != QDialog.Accepted:
            return None
        return dialog.chosen()
    finally:
        dialog.deleteLater()


def _hex8(color: QColor) -> str:
    """`color` as RRGGBBAA, matching `colours_panel.parse_hex_input`'s order
    rather than Qt's own `#AARRGGBB`."""
    return f"{color.red():02X}{color.green():02X}{color.blue():02X}{color.alpha():02X}"


def _divider() -> QFrame:
    divider = QFrame()
    divider.setFrameShape(QFrame.HLine)
    divider.setFrameShadow(QFrame.Sunken)
    return divider


def _add_section(layout, title: str) -> None:
    """A bold header, preceded by a divider unless it opens the page."""
    if layout.count():
        layout.addWidget(_divider())
    layout.addWidget(QLabel(f"<b>{title}</b>"))


def _note(text: str) -> QLabel:
    """A row's explanation: small, so the notes do not outweigh the controls."""
    note = QLabel(f"<small>{html.escape(text, quote=False)}</small>")
    note.setWordWrap(True)
    return note


class _FilterSection:
    """One Keybinds tab section as its filter box sees it.

    `chrome` is the header and any note under it, shown while any row is.
    `divider` is the rule above the header, shown only below another shown
    section. Each row is `(match, widgets)`, `match` taking the filter text
    and the live `shortcut_rows` by id.
    """

    def __init__(self, title: str, chrome: list[QWidget]) -> None:
        self.title = title
        self.chrome = chrome
        self.divider: QWidget | None = None
        self.rows: list[tuple[object, tuple[QWidget, ...]]] = []


def _scrolled(page: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(page)
    return scroll


class SettingsDialog(QDialog):
    """Preferences for the window that owns it.

    Reads and writes through the window's own methods (`set_keybind` and
    `set_selection_shade_colour`) rather than touching QActions or the
    settings store directly. That keeps one path from a preference to its
    effect, and it is what lets this dialog work against a window built with
    no settings store at all: the change applies, it simply is not saved.
    """

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        #: Set while this dialog is driving a widget itself, so the resulting
        #: `keySequenceChanged` is not mistaken for the user typing. Without
        #: it, refusing a conflict re-enters the refusal with the value it
        #: just restored.
        self._applying = False
        self._keybind_edits: dict[str, tuple[QKeySequenceEdit, QKeySequenceEdit]] = {}
        #: `(tool name, option name)` -> its control. **Built options only**:
        #: an unbuilt one is rendered, disabled, and deliberately left out, so
        #: no refresh or reset path can reach a control that would raise.
        self._tool_option_fields: dict[tuple[str, str], object] = {}
        #: The one shared row's control, kept separately because it is not
        #: keyed by a tool: four of them share it.
        self._selection_mode_field = None
        #: A row's name label, kept so the cycle hint under it can be redrawn
        #: when a rebind moves a command into or out of a cycle group.
        self._keybind_labels: dict[str, QLabel] = {}
        #: Modifier slot -> its wheel action combo. Kept apart from
        #: `_keybind_edits`, which holds exactly one row per registry command.
        self._wheel_combos: dict[str, QComboBox] = {}
        self.constrain_combo: QComboBox | None = None
        #: The Keybinds tab's sections in display order, for its filter box.
        self._keybind_sections: list[_FilterSection] = []
        #: The "Primary" / "Secondary" column titles, hidden with the last
        #: command row a filter leaves.
        self._keybind_column_titles: tuple[QWidget, ...] = ()

        self.setWindowTitle("Preferences")
        self.resize(*DEFAULT_DIALOG_SIZE)

        # Parented now, not at `addWidget` below: if a page builder raises, the
        # pages already built must still die with the dialog.
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_general_tab(), "General")
        self.tabs.addTab(self._build_appearance_tab(), "Appearance")
        self.tabs.addTab(self._build_theme_tab(), "Theme")
        self.tabs.addTab(self._build_canvas_tab(), "Canvas")
        # **Before Keybinds, and the order is load-bearing for a test
        # rather than only for reading order.** Options before keys reads
        # naturally, and keeping Keybinds last is what stops the visible-rows
        # test (which used to find its tab as `count() - 1`) from silently
        # measuring this page's viewport instead. That test now looks its tab
        # up by name, so this ordering is taste; the lookup is the fix.
        self.tabs.addTab(self._build_tools_tab(), "Tools")
        self._keybinds_tab = self._build_keybinds_tab()
        self.tabs.addTab(self._keybinds_tab, "Keybinds")

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        buttons.button(QDialogButtonBox.Close).clicked.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(buttons)

    # ------------------------------------------------------------------
    # General
    # ------------------------------------------------------------------

    def _build_general_tab(self) -> QWidget:
        """How documents start, open and close, the default drawing colours,
        and how Levels numbers its gamma.

        **Returns a `QScrollArea`, like the Tools and Keybinds tabs**, because
        this page outgrew the dialog. A column of word-wrapped `QLabel`s does
        not refuse to fit when it runs out of room: each reports a minimum of
        about one line, so they compress to one line each and the text is
        clipped mid-glyph, tops of letters showing. Six of the eight notes here
        rendered that way. Scrolling is also what keeps this page from setting
        the dialog's minimum height for every other tab.

        **The default pair lives here, not in Appearance, on purpose.**
        Appearance is reserved for how daubED's own window looks; a default
        drawing colour is a property of documents this program edits, the
        same category General already covers.
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._add_new_image_rows(layout)
        self._add_open_and_close_rows(layout)
        self._add_default_colour_rows(layout)
        self._add_adjustment_rows(layout)
        self._add_settings_file_rows(layout)
        layout.addStretch(1)
        self._refresh_default_colour_buttons()

        return _scrolled(tab)

    def _add_new_image_rows(self, layout) -> None:
        _add_section(layout, "New images")

        new_image_row = QHBoxLayout()
        new_image_row.addWidget(QLabel("New image size:"))
        self.new_image_width_box = QSpinBox()
        self.new_image_width_box.setRange(1, 10000)
        self.new_image_width_box.setValue(self._window.new_image_size[0])
        self.new_image_width_box.valueChanged.connect(self._on_new_image_size_changed)
        new_image_row.addWidget(self.new_image_width_box)
        new_image_row.addWidget(QLabel("x"))
        self.new_image_height_box = QSpinBox()
        self.new_image_height_box.setRange(1, 10000)
        self.new_image_height_box.setValue(self._window.new_image_size[1])
        self.new_image_height_box.valueChanged.connect(self._on_new_image_size_changed)
        new_image_row.addWidget(self.new_image_height_box)
        new_image_row.addStretch(1)
        layout.addLayout(new_image_row)
        layout.addWidget(
            _note(
                "The size File > New opens on, unless it opens on the last "
                "answer (below). A size you type there does not change this."
            )
        )

        self.new_image_white_box = QCheckBox("Fill new images with white")
        self.new_image_white_box.setChecked(self._window.new_image_white_background)
        self.new_image_white_box.toggled.connect(
            self._window.set_new_image_white_background
        )
        layout.addWidget(self.new_image_white_box)
        layout.addWidget(
            _note(
                "Sets File > New's Fill with white box. Off, new images start "
                "transparent."
            )
        )

        self.new_image_skip_dialog_box = QCheckBox(
            "Skip the File > New dialog and reuse the last answer"
        )
        self.new_image_skip_dialog_box.setChecked(self._window.new_image_skip_dialog)
        self.new_image_skip_dialog_box.toggled.connect(
            self._window.set_new_image_skip_dialog
        )
        layout.addWidget(self.new_image_skip_dialog_box)
        layout.addWidget(
            _note(
                "New uses the size and background you last chose. The dialog "
                "still opens when the last image was indexed, since a palette "
                "has to be chosen each time."
            )
        )

        self.new_image_open_on_last_box = QCheckBox(
            "Open the File > New dialog on the last answer"
        )
        self.new_image_open_on_last_box.setChecked(self._window.new_image_open_on_last)
        self.new_image_open_on_last_box.toggled.connect(
            self._window.set_new_image_open_on_last
        )
        layout.addWidget(self.new_image_open_on_last_box)
        layout.addWidget(
            _note(
                "The dialog starts on the size, fill and kind you last chose "
                "instead of the size above. Skipping the dialog still wins for "
                "a truecolour image."
            )
        )

    def _add_open_and_close_rows(self, layout) -> None:
        _add_section(layout, "Opening and closing")

        self.reopen_activates_existing_box = QCheckBox(
            "Switch to the open copy instead of opening the file again"
        )
        self.reopen_activates_existing_box.setChecked(
            self._window.reopen_activates_existing
        )
        self.reopen_activates_existing_box.toggled.connect(
            self._window.set_reopen_activates_existing
        )
        layout.addWidget(self.reopen_activates_existing_box)
        layout.addWidget(
            _note(
                "Off, opening it again gives a second, independent copy, and "
                "either copy can be saved over the original."
            )
        )

        self.open_truecolour_box = QCheckBox(
            "Open indexed images in truecolour mode"
        )
        self.open_truecolour_box.setChecked(
            self._window.open_indexed_as_truecolour
        )
        self.open_truecolour_box.toggled.connect(
            self._window.set_open_indexed_as_truecolour
        )
        layout.addWidget(self.open_truecolour_box)
        layout.addWidget(
            _note(
                "Paint with any colour and use layer opacity and blend modes "
                "on a paletted image. Saving keeps the indexed file until you "
                "use a colour its palette lacks."
            )
        )

        # Indented and enabled only alongside its parent: on its own it would
        # read as a preference that does nothing, which is exactly what it is
        # while the setting above is off.
        self.open_truecolour_native_box = QCheckBox(
            "Also open indexed .daub files in truecolour"
        )
        self.open_truecolour_native_box.setChecked(
            self._window.open_indexed_native_as_truecolour
        )
        self.open_truecolour_native_box.toggled.connect(
            self._window.set_open_indexed_native_as_truecolour
        )
        self.open_truecolour_box.toggled.connect(
            self.open_truecolour_native_box.setEnabled
        )
        self.open_truecolour_native_box.setEnabled(
            self.open_truecolour_box.isChecked()
        )
        native_row = QHBoxLayout()
        native_row.addSpacing(INDENT)
        native_row.addWidget(self.open_truecolour_native_box)
        native_row.addStretch(1)
        layout.addLayout(native_row)

        native_row_note = QHBoxLayout()
        native_row_note.addSpacing(INDENT)
        native_row_note.addWidget(
            _note(
                "Off, a .daub file opens in the mode it was saved in. On, its "
                "next save stores colours rather than palette indices."
            )
        )
        layout.addLayout(native_row_note)

        tagged_row = QHBoxLayout()
        tagged_row.addWidget(QLabel("Images tagged with another colour profile:"))
        self.open_tagged_profile_combo = QComboBox()
        for mode in OPEN_TAGGED_PROFILE_MODES:
            self.open_tagged_profile_combo.addItem(OPEN_TAGGED_PROFILE_LABELS[mode], mode)
        self.open_tagged_profile_combo.setCurrentIndex(
            self.open_tagged_profile_combo.findData(self._window.open_tagged_profile)
        )
        self.open_tagged_profile_combo.currentIndexChanged.connect(
            self._on_open_tagged_profile_changed
        )
        tagged_row.addWidget(self.open_tagged_profile_combo)
        tagged_row.addStretch(1)
        layout.addLayout(tagged_row)
        layout.addWidget(
            _note(
                "On open and on import, for an image tagged Display P3, say. "
                "Converting makes it look as a colour-managed viewer shows it. "
                "Indexed images keep their colours; Image > Color Profile... "
                "converts them."
            )
        )

        recent_row = QHBoxLayout()
        recent_row.addWidget(QLabel("Recent files to keep:"))
        self.recent_limit_box = QSpinBox()
        self.recent_limit_box.setRange(MIN_RECENT_LIMIT, MAX_RECENT_LIMIT)
        self.recent_limit_box.setValue(self._window.recent_limit)
        self.recent_limit_box.valueChanged.connect(self._window.set_recent_limit)
        recent_row.addWidget(self.recent_limit_box)
        recent_row.addStretch(1)
        layout.addLayout(recent_row)
        layout.addWidget(
            _note(
                "How many File > Open Recent lists. 0 turns the list off; "
                "Clear Recent Files there empties it."
            )
        )

        doom_index_row = QHBoxLayout()
        doom_index_row.addWidget(QLabel("Doom picture transparent index:"))
        self.doom_transparent_index_box = QSpinBox()
        self.doom_transparent_index_box.setRange(0, 255)
        self.doom_transparent_index_box.setValue(
            self._window.doom_picture_transparent_index
        )
        self.doom_transparent_index_box.valueChanged.connect(
            self._on_doom_transparent_index_changed
        )
        doom_index_row.addWidget(self.doom_transparent_index_box)
        doom_index_row.addStretch(1)
        layout.addLayout(doom_index_row)
        layout.addWidget(
            _note(
                "The palette index a Doom picture's (.lmp) transparent gaps "
                "open as, from the next one you open. 247 suits Doom's own "
                "palette; Heretic, Hexen or custom palettes may need another."
            )
        )

        self.confirm_discard_box = QCheckBox("Ask before discarding unsaved changes")
        self.confirm_discard_box.setChecked(self._window.confirm_discard)
        self.confirm_discard_box.toggled.connect(self._window.set_confirm_discard)
        layout.addWidget(self.confirm_discard_box)
        layout.addWidget(
            _note(
                "Off, closing a document or group, or quitting, discards "
                "unsaved changes without asking."
            )
        )

    def _add_default_colour_rows(self, layout) -> None:
        _add_section(layout, "Colours")

        default_row = QHBoxLayout()
        default_row.addWidget(QLabel("Default colours:"))
        default_row.addWidget(QLabel("Primary"))
        self.default_primary_button = QPushButton()
        self.default_primary_button.clicked.connect(
            self._choose_default_primary_colour
        )
        default_row.addWidget(self.default_primary_button)
        default_row.addWidget(QLabel("Secondary"))
        self.default_secondary_button = QPushButton()
        self.default_secondary_button.clicked.connect(
            self._choose_default_secondary_colour
        )
        default_row.addWidget(self.default_secondary_button)
        default_row.addStretch(1)
        layout.addLayout(default_row)
        layout.addWidget(
            _note(
                "The colours each session starts with, and what the Colours "
                "panel's Reset button restores."
            )
        )

    def _add_adjustment_rows(self, layout) -> None:
        _add_section(layout, "Adjustments")

        row = QHBoxLayout()
        row.addWidget(QLabel("Levels gamma:"))
        self.levels_gamma_combo = QComboBox()
        for mode in LEVELS_GAMMA_NUMBERINGS:
            self.levels_gamma_combo.addItem(LEVELS_GAMMA_LABELS[mode], mode)
        self.levels_gamma_combo.setCurrentIndex(
            self.levels_gamma_combo.findData(self._window.levels_gamma_numbering)
        )
        self.levels_gamma_combo.currentIndexChanged.connect(
            self._on_levels_gamma_numbering_changed
        )
        row.addWidget(self.levels_gamma_combo)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(
            _note(
                "Which way Levels' Gamma box is numbered. Presets and macros mean "
                "the same change either way, and step lists always show the "
                "Paint.NET number."
            )
        )

    def _add_settings_file_rows(self, layout) -> None:
        _add_section(layout, "Settings file")

        row = QHBoxLayout()
        self.export_settings_button = QPushButton("Export Settings...")
        self.export_settings_button.clicked.connect(self._on_export_settings)
        row.addWidget(self.export_settings_button)
        self.import_settings_button = QPushButton("Import Settings...")
        self.import_settings_button.clicked.connect(self._on_import_settings)
        row.addWidget(self.import_settings_button)
        row.addStretch(1)
        layout.addLayout(row)
        if self._window._settings is None:
            for button in (self.export_settings_button, self.import_settings_button):
                button.setEnabled(False)
                button.setToolTip(NO_SETTINGS_STORE)
        layout.addWidget(
            _note(
                "Preferences, tool defaults, key and wheel bindings and favourite "
                "colours, in one file. Window layout and recent files stay here."
            )
        )

    def _on_export_settings(self) -> None:
        default_name = f"settings{settings_transfer.EXPORT_SUFFIX}"
        path = choose_settings_export_path(self, default_name)
        if not path:
            return
        try:
            self._window.export_settings(path)
        except OSError as exc:
            show_settings_error(self, f"The settings could not be exported: {exc}")
            return
        self._report(f"Exported settings: {Path(path).name}")

    def _on_import_settings(self) -> None:
        """Read, show what would change, and apply only on Import. Nothing is
        written before the summary is answered.

        **The dialog is rebuilt afterwards rather than refreshed.** It is
        built once and reused, and every control on it was written through
        it until now; an import changes them all from outside, and a rebuild
        cannot miss one the way a hand-written refresh can. Deferred, since
        this slot runs on the dialog being replaced."""
        path = choose_settings_import_file(self)
        if not path:
            return
        try:
            file = settings_transfer.read(path)
        except (OSError, settings_transfer.SettingsFileError) as exc:
            show_settings_error(self, f"This file cannot be imported as settings: {exc}")
            return
        plan = self._window.plan_settings_import(file)
        chosen = ask_settings_import(self, plan)
        if not chosen:
            return
        try:
            backup = self._window.import_settings(plan.restricted_to(chosen))
        except settings_transfer.SettingsImportPartial as exc:
            show_settings_error(
                self,
                f"The import stopped part-way ({exc.cause}), so only some settings "
                f"changed. Importing the backup {exc.backup.name}, in "
                f"{exc.backup.parent}, restores the settings from before it.",
            )
        except OSError as exc:
            show_settings_error(self, f"Nothing was imported: {exc}")
            return
        else:
            self._report(f"Settings imported. Backup: {backup.name}")
        # A timer owned by this dialog, not a bare `singleShot`, so a dialog
        # deleted first takes the pending rebuild with it.
        window = self._window
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: window.rebuild_preferences(self))
        timer.start(0)

    def _stored_hidpi_mode(self) -> str:
        settings = self._window._settings
        return "auto" if settings is None else settings.hidpi_mode

    def _on_new_image_size_changed(self) -> None:
        width = self.new_image_width_box.value()
        height = self.new_image_height_box.value()
        self._window.set_new_image_size(width, height)
        self._report(f"New image size: {width}x{height}")

    def _on_doom_transparent_index_changed(self, index: int) -> None:
        self._window.set_doom_picture_transparent_index(index)
        self._report(f"Doom picture transparent index: {index}")

    def _on_colour_readout_mode_changed(self) -> None:
        mode = self.colour_readout_combo.currentData()
        self._window.set_colour_readout_mode(mode)
        self._report(f"Status bar colour readout: {mode.upper()}")

    def _on_levels_gamma_numbering_changed(self) -> None:
        mode = self.levels_gamma_combo.currentData()
        self._window.set_levels_gamma_numbering(mode)
        self._report(f"Levels gamma: {LEVELS_GAMMA_LABELS[mode]}")

    # ------------------------------------------------------------------
    # Appearance
    # ------------------------------------------------------------------

    def _build_appearance_tab(self) -> QWidget:
        """Panels and window settings, including the status bar. The window
        theme has its own tab, and the image on screen belongs to Canvas."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._add_panel_rows(layout)
        self._add_window_rows(layout)
        layout.addStretch(1)

        # Scrolled like General, for General's reason: word-wrapped notes
        # compress to one clipped line each once a page outgrows the dialog.
        return _scrolled(tab)

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------

    def _build_theme_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Above the grid: below it, the row sat past the bottom of the page at
        # the default dialog size, so the buttons read as missing.
        file_row = QHBoxLayout()
        self.new_theme_button = QPushButton("New Theme...")
        self.new_theme_button.setToolTip("Make a theme from the colours on screen")
        self.new_theme_button.clicked.connect(self._on_new_theme)
        file_row.addWidget(self.new_theme_button)
        self.edit_theme_button = QPushButton("Edit Theme...")
        self.edit_theme_button.clicked.connect(self._on_edit_theme)
        file_row.addWidget(self.edit_theme_button)
        self.import_theme_button = QPushButton("Import Theme...")
        self.import_theme_button.clicked.connect(self._on_import_theme)
        file_row.addWidget(self.import_theme_button)
        self.export_theme_button = QPushButton("Export Theme...")
        self.export_theme_button.clicked.connect(self._on_export_theme)
        file_row.addWidget(self.export_theme_button)
        self.remove_theme_button = QPushButton("Remove Theme")
        self.remove_theme_button.setToolTip(
            "Delete the active imported theme's file. Built-in themes cannot be removed."
        )
        self.remove_theme_button.clicked.connect(self._on_remove_theme)
        file_row.addWidget(self.remove_theme_button)
        file_row.addStretch(1)
        layout.addLayout(file_row)

        self.theme_grid = ThemeGrid()
        layout.addWidget(self.theme_grid)

        self._fill_theme_grid()
        self.theme_grid.chosen.connect(self._on_window_theme_changed)
        self.theme_grid.menu_requested.connect(self._on_theme_menu_requested)
        layout.addWidget(
            _note(
                "System follows the desktop. The theme colours the window and "
                "the area around the image, never the image itself."
            )
        )
        self.theme_failures_note = _note("")
        layout.addWidget(self.theme_failures_note)
        self._refresh_theme_failures()
        layout.addStretch(1)
        # Imported swatches can wrap onto extra rows; keep them reachable.
        scroll = _scrolled(tab)
        # Tab from the tab bar goes straight to New Theme, not the viewport.
        scroll.setFocusPolicy(Qt.NoFocus)
        return scroll

    def _fill_theme_grid(self) -> None:
        """Show every theme, a row per family plus Custom when any are
        imported, check the active one, and grey Remove on a built-in.
        Checking a cell emits nothing: it is not a choice."""
        rows = [(family.label, family.members) for family in themes.FAMILIES]
        custom = themes.user_themes()
        if custom:
            rows.append(("Custom", [(theme, theme.label) for theme in custom]))
        self.theme_grid.set_rows(rows)
        self.theme_grid.set_current(self._window.window_theme)
        self._sync_theme_file_buttons()

    def select_theme(self, name: str) -> None:
        """Click `name`'s cell, so it applies as a user's choice would."""
        self.theme_grid.cell(name).click()

    def current_theme_name(self) -> str | None:
        """The checked cell's theme name."""
        return self.theme_grid.current_name()

    def _sync_theme_file_buttons(self) -> None:
        """Remove applies only to an imported theme, since a built-in has no
        file to delete. Edit works on every theme, a built-in by copy."""
        imported = self._window.window_theme.startswith(themes.USER_PREFIX)
        self.edit_theme_button.setToolTip(
            "Change the colours of the active imported theme"
            if imported
            else "Change the colours of a copy of the active theme. "
            "Built-in themes stay as they are."
        )
        self.remove_theme_button.setEnabled(imported)

    def _refresh_theme_failures(self) -> None:
        """Say how many files in the themes folder did not load, the reasons
        on the tooltip, or nothing at all when every file did."""
        failures = themes.read_folder()[1]
        self.theme_failures_note.setVisible(bool(failures))
        if not failures:
            return
        count = "1 file" if len(failures) == 1 else f"{len(failures)} files"
        self.theme_failures_note.setText(
            f"<small>{count} in the themes folder could not be read.</small>"
        )
        # A tag, because a tooltip with none is shown as plain text and the
        # escapes would read literally.
        lines = _capped_lines(f"{item.name}: {item.reason}" for item in failures)
        self.theme_failures_note.setToolTip(
            f"<span>{'<br>'.join(html.escape(line) for line in lines)}</span>"
        )

    def _on_new_theme(self) -> None:
        """Start from what is on screen, as Export does, so this works under
        System too."""
        self._edit_active_copy("New theme", QApplication.instance().palette())

    def _on_edit_theme(self) -> None:
        if not self._window.window_theme.startswith(themes.USER_PREFIX):
            # A built-in has no file, so its edit saves as a new Custom theme,
            # seeded from the theme itself so nothing applied on top leaks in.
            # System has no palette of its own and seeds from the screen.
            active = themes.active()
            if active.palette is not None:
                palette = active.palette()
            else:
                palette = QApplication.instance().palette()
            self._edit_active_copy(f"Edit a copy of {active.label}", palette)
            return
        file = self._window.active_user_theme()
        if file is None:
            return
        # Through the built theme, so a file that left colours out opens with
        # the ones on screen rather than with gaps.
        theme = themes.theme_from_file(file)
        self._edit_theme(
            "Edit theme",
            file.name,
            themes.colours_of(theme.palette()),
            themes.canvas_colours_of(theme.canvas),
            editing=file,
        )

    def _edit_active_copy(self, title: str, palette) -> None:
        """Open the editor on a copy of the active theme, coloured from
        `palette`, saving as a new Custom theme."""
        active = themes.active()
        self._edit_theme(
            title,
            f"{active.label} copy",
            themes.colours_of(palette),
            themes.canvas_colours_of(active.canvas),
            editing=None,
        )

    def _theme_menu(self) -> QMenu:
        """The theme cell's context menu: the active theme's actions, each
        enabled as its button is. An action's data is the handler to run."""
        menu = QMenu(self)
        for button, handler in (
            (self.edit_theme_button, self._on_edit_theme),
            (self.export_theme_button, self._on_export_theme),
            (self.remove_theme_button, self._on_remove_theme),
        ):
            action = menu.addAction(button.text())
            action.setEnabled(button.isEnabled())
            action.setData(handler)
        return menu

    def _on_theme_menu_requested(self, _name: str, pos) -> None:
        menu = self._theme_menu()
        try:
            action = menu.exec_(pos)
        finally:
            menu.deleteLater()
        if action is not None:
            # Deferred: Edit and Remove rebuild the grid, deleting the cell
            # whose context-menu handler is still on the stack here.
            QTimer.singleShot(0, action.data())

    def _edit_theme(self, title, name, colours, canvas, *, editing) -> None:
        """Run the editor and keep what it returns. Saving under the edited
        theme's own name replaces it without asking; any other imported theme
        of that name is asked about first. A rename leaves the old file."""
        file = edit_theme(
            self, title, name, colours, canvas, self._window.colour_swatches()
        )
        if file is None:
            return
        label = themes.display_name(file.name)
        existing = theme_store.find(themes.read_folder()[0], label)
        own = editing is not None and existing is not None and existing.stem == editing.stem
        # Asked under the existing theme's name as listed, not as typed.
        if existing is not None and not own and not confirm_replace_theme(
            self, existing.name
        ):
            return
        try:
            self._window.install_user_theme(file)
        except OSError as exc:
            show_error(self, f"The theme could not be saved: {exc}")
            return
        self._fill_theme_grid()
        self._refresh_theme_failures()
        self._report(f"Theme: {themes.active().label}")

    def _on_import_theme(self) -> None:
        path = choose_import_file(self)
        if not path:
            return
        try:
            file = theme_store.read(path)
        except (OSError, theme_store.ThemeError) as exc:
            show_error(self, f"This file cannot be imported as a theme: {exc}")
            return
        replaces = theme_store.find(
            themes.read_folder()[0], themes.display_name(file.name)
        )
        if not ask_theme_import(self, _import_summary(file, replaces is not None)):
            return
        try:
            self._window.install_user_theme(file)
        except OSError as exc:
            show_error(self, f"The theme could not be saved: {exc}")
            return
        self._fill_theme_grid()
        self._refresh_theme_failures()
        self._report(f"Theme: {themes.active().label}")

    def _on_export_theme(self) -> None:
        label = themes.active().label
        default_name = f"{theme_store.slug(label)}{theme_store.EXPORT_SUFFIX}"
        path = choose_export_path(self, default_name)
        if not path:
            return
        try:
            self._window.export_window_theme(path)
        except OSError as exc:
            show_error(self, f"The theme could not be exported: {exc}")
            return
        self._report(f"Exported theme: {label}")

    def _on_remove_theme(self) -> None:
        label = themes.active().label
        if not confirm_remove(self, label):
            return
        try:
            self._window.remove_user_theme()
        except OSError as exc:
            show_error(self, f"The theme could not be removed: {exc}")
            return
        self._fill_theme_grid()
        self._refresh_theme_failures()
        self._report(f"Removed theme: {label}")

    def _add_panel_rows(self, layout) -> None:
        _add_section(layout, "Panels")

        icon_size_row = QHBoxLayout()
        icon_size_row.addWidget(QLabel("Tool icon size:"))
        self.tool_icon_size_combo = QComboBox()
        for label, size in zip(TOOL_ICON_SIZE_LABELS, TOOL_ICON_SIZES):
            self.tool_icon_size_combo.addItem(f"{label} ({size}px)", size)
        self.tool_icon_size_combo.setCurrentIndex(
            self.tool_icon_size_combo.findData(self._window.tool_icon_size)
        )
        self.tool_icon_size_combo.currentIndexChanged.connect(
            self._on_tool_icon_size_changed
        )
        icon_size_row.addWidget(self.tool_icon_size_combo)
        icon_size_row.addStretch(1)
        layout.addLayout(icon_size_row)
        layout.addWidget(
            _note(
                "How large the Tools dock draws its icons. The main toolbar "
                "is not affected."
            )
        )

        thumbnail_row = QHBoxLayout()
        thumbnail_row.addWidget(QLabel("Document strip thumbnail size:"))
        self.thumbnail_size_box = QSpinBox()
        self.thumbnail_size_box.setRange(MIN_THUMBNAIL_BOX, MAX_THUMBNAIL_BOX)
        self.thumbnail_size_box.setValue(self._window.document_thumbnail_size)
        self.thumbnail_size_box.valueChanged.connect(self._on_thumbnail_size_changed)
        thumbnail_row.addWidget(self.thumbnail_size_box)
        thumbnail_row.addStretch(1)
        layout.addLayout(thumbnail_row)
        layout.addWidget(
            _note(
                "The side of each thumbnail in the open-documents strip, in "
                "pixels. Larger ones make the strip taller, which raises the "
                "window's smallest size."
            )
        )

        layer_thumbnail_row = QHBoxLayout()
        layer_thumbnail_row.addWidget(QLabel("Layers panel thumbnail size:"))
        # **One step below the smallest size stands for Off**, the idiom Qt's
        # special value text is built for: a range of 0 to 64 would let 1 to
        # 15 be typed, sizes the setting does not accept.
        self.layer_thumbnail_size_box = QSpinBox()
        self.layer_thumbnail_size_box.setRange(
            MIN_LAYER_THUMBNAIL_BOX - 1, MAX_LAYER_THUMBNAIL_BOX
        )
        self.layer_thumbnail_size_box.setSpecialValueText("Off")
        self.layer_thumbnail_size_box.setValue(
            self._layer_thumbnail_box_value(self._window.layer_thumbnail_size)
        )
        self.layer_thumbnail_size_box.valueChanged.connect(
            self._on_layer_thumbnail_size_changed
        )
        layer_thumbnail_row.addWidget(self.layer_thumbnail_size_box)
        layer_thumbnail_row.addStretch(1)
        layout.addLayout(layer_thumbnail_row)
        layout.addWidget(
            _note(
                "The side of each thumbnail in the Layers panel, in pixels, "
                "or Off for names only. They update when a stroke finishes."
            )
        )

        favourite_rows_row = QHBoxLayout()
        favourite_rows_row.addWidget(QLabel("Favourite palette rows:"))
        self.favourite_rows_box = QSpinBox()
        self.favourite_rows_box.setRange(MIN_FAVOURITE_ROWS, MAX_FAVOURITE_ROWS)
        self.favourite_rows_box.setValue(self._window.favourite_rows)
        self.favourite_rows_box.valueChanged.connect(self._on_favourite_rows_changed)
        favourite_rows_row.addWidget(self.favourite_rows_box)
        favourite_rows_row.addStretch(1)
        layout.addLayout(favourite_rows_row)
        layout.addWidget(
            _note(
                "How many rows of favourite colours to show before scrolling. "
                "Drag the bar above the strip to change it. Rows come from the "
                "palette, then the Tools panel; with few columns, fewer may fit."
            )
        )

        favourite_columns_row = QHBoxLayout()
        favourite_columns_row.addWidget(QLabel("Favourite palette columns:"))
        # The lowest value stands for Auto, as Off does on the thumbnail box.
        self.favourite_columns_box = QSpinBox()
        self.favourite_columns_box.setRange(MIN_FAVOURITE_COLUMNS, MAX_FAVOURITE_COLUMNS)
        self.favourite_columns_box.setSpecialValueText("Auto")
        # Typing "16" applied 1 column first, whose huge swatches grew the window.
        self.favourite_columns_box.setKeyboardTracking(False)
        self.favourite_columns_box.setValue(self._window.favourite_columns)
        self.favourite_columns_box.valueChanged.connect(
            self._on_favourite_columns_changed
        )
        favourite_columns_row.addWidget(self.favourite_columns_box)
        favourite_columns_row.addStretch(1)
        layout.addLayout(favourite_columns_row)
        layout.addWidget(
            _note(
                "Swatches per row. The swatches resize with the panel so colours "
                "keep their places; Auto fits as many as the panel's width allows."
            )
        )

        self.keep_favourites_box = QCheckBox("Keep favourite colours between runs")
        self.keep_favourites_box.setChecked(self._window.keep_favourites)
        self.keep_favourites_box.toggled.connect(self._window.set_keep_favourites)
        layout.addWidget(self.keep_favourites_box)
        layout.addWidget(
            _note(
                "Off, each launch starts from the default favourites. Your "
                "changes are still saved, so turning this back on restores them."
            )
        )

    def _add_window_rows(self, layout) -> None:
        """The colour readout, and the disabled HiDPI row.

        The HiDPI row gets the same treatment the Adjustments menu gives
        Curves and the options strip gives an unbuilt tool option: present,
        named, and carrying why it cannot be used, so a deliberate gap reads
        as a roadmap rather than as a control that stopped working.
        """
        _add_section(layout, "Window")

        colour_readout_row = QHBoxLayout()
        colour_readout_row.addWidget(QLabel("Status bar colour readout:"))
        self.colour_readout_combo = QComboBox()
        for mode in COLOUR_READOUT_MODES:
            self.colour_readout_combo.addItem(mode.upper(), mode)
        self.colour_readout_combo.setCurrentText(
            self._window.colour_readout_mode.upper()
        )
        self.colour_readout_combo.currentIndexChanged.connect(
            self._on_colour_readout_mode_changed
        )
        colour_readout_row.addWidget(self.colour_readout_combo)
        colour_readout_row.addStretch(1)
        layout.addLayout(colour_readout_row)
        layout.addWidget(
            _note(
                "How the status bar shows the colour under the cursor. The "
                "button beside the readout switches it too."
            )
        )

        hidpi_row = QHBoxLayout()
        self.hidpi_label = QLabel("HiDPI scaling:")
        self.hidpi_label.setEnabled(False)
        self.hidpi_combo = QComboBox()
        for mode in HIDPI_MODES:
            self.hidpi_combo.addItem(mode.capitalize(), mode)
        # Shows the stored word, though nothing reads it yet. A word this
        # build has no item for shows Auto.
        self.hidpi_combo.setCurrentIndex(
            max(self.hidpi_combo.findData(self._stored_hidpi_mode()), 0)
        )
        self.hidpi_combo.setEnabled(False)
        self.hidpi_combo.setToolTip(HIDPI_UNBUILT)
        self.hidpi_combo.setStatusTip(HIDPI_UNBUILT)
        hidpi_row.addWidget(self.hidpi_label)
        hidpi_row.addWidget(self.hidpi_combo)
        hidpi_row.addStretch(1)
        layout.addLayout(hidpi_row)
        layout.addWidget(_note(HIDPI_UNBUILT))

    # ------------------------------------------------------------------
    # Canvas
    # ------------------------------------------------------------------

    def _build_canvas_tab(self) -> QWidget:
        """How the image looks on screen: zoom, the pointer over it, the
        selection tint and the onion skin. None of it touches a pixel."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._add_zoom_rows(layout)
        self._add_pointer_rows(layout)
        self._add_selection_rows(layout)
        self._add_onion_rows(layout)
        layout.addStretch(1)
        self._refresh_wash_button()

        # Scrolled like General, for General's reason.
        return _scrolled(tab)

    def _add_zoom_rows(self, layout) -> None:
        _add_section(layout, "Zoom")

        open_zoom_row = QHBoxLayout()
        open_zoom_row.addWidget(QLabel("Open new documents at:"))
        self.open_zoom_mode_combo = QComboBox()
        for mode in OPEN_ZOOM_MODES:
            label = "Fit to Window" if mode == "fit" else "Actual Size"
            self.open_zoom_mode_combo.addItem(label, mode)
        self.open_zoom_mode_combo.setCurrentIndex(
            self.open_zoom_mode_combo.findData(self._window.open_zoom_mode)
        )
        self.open_zoom_mode_combo.currentIndexChanged.connect(
            self._on_open_zoom_mode_changed
        )
        open_zoom_row.addWidget(self.open_zoom_mode_combo)
        open_zoom_row.addStretch(1)
        layout.addLayout(open_zoom_row)
        layout.addWidget(
            _note(
                "The zoom a new or opened document starts at. Fit to Window "
                "picks the largest step the image fits at."
            )
        )

        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Zoom smoothing:"))
        self.zoom_interpolation_combo = QComboBox()
        for mode in ZOOM_INTERPOLATION_MODES:
            self.zoom_interpolation_combo.addItem(mode.capitalize(), mode)
        self.zoom_interpolation_combo.setCurrentIndex(
            self.zoom_interpolation_combo.findData(self._window.zoom_interpolation)
        )
        self.zoom_interpolation_combo.currentIndexChanged.connect(
            self._on_zoom_interpolation_changed
        )
        zoom_row.addWidget(self.zoom_interpolation_combo)
        zoom_row.addStretch(1)
        layout.addLayout(zoom_row)
        layout.addWidget(
            _note(
                "How pixels are drawn at zoom steps that do not land on whole "
                "screen pixels. Auto smooths only those steps; Nearest keeps "
                "every step sharp; Smooth resamples every step."
            )
        )

    def _add_pointer_rows(self, layout) -> None:
        _add_section(layout, "Pointer")

        self.brush_outline_box = QCheckBox("Show brush outline at the pointer")
        self.brush_outline_box.setChecked(self._window.brush_outline)
        self.brush_outline_box.toggled.connect(self._window.set_brush_outline)
        layout.addWidget(self.brush_outline_box)
        layout.addWidget(
            _note(
                "Outlines the pixels one dab would cover for any tool with a "
                "Size, and the pixel the Picker samples. With the tool's icon "
                "off, this also gives those tools a crosshair."
            )
        )

        self.tool_icon_cursor_box = QCheckBox("Show the tool's icon at the pointer")
        self.tool_icon_cursor_box.setChecked(self._window.tool_icon_cursor)
        self.tool_icon_cursor_box.toggled.connect(self._window.set_tool_icon_cursor)
        layout.addWidget(self.tool_icon_cursor_box)
        layout.addWidget(
            _note(
                "Over the image, the pointer is a small crosshair on the exact "
                "pixel with the active tool's icon beside it."
            )
        )

    def _add_selection_rows(self, layout) -> None:
        """The selection wash as a swatch and a Clear.

        **One setting, not two**: an empty colour already means "outline
        only", so there is no separate on/off box: two keys that can disagree
        about whether shading is on would be one more state than the feature
        has. `Clear` is an action on that one value rather than a second
        state, which is the same shape the keybind rows use.
        """
        _add_section(layout, "Selection")

        row = QHBoxLayout()
        row.addWidget(QLabel("Selection tint:"))
        self.wash_button = QPushButton()
        self.wash_button.clicked.connect(self._choose_wash_colour)
        row.addWidget(self.wash_button)
        self.wash_clear_button = QPushButton("Clear")
        self.wash_clear_button.clicked.connect(lambda: self._set_wash_colour(""))
        row.addWidget(self.wash_clear_button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(
            _note(
                "The colour a selected area is tinted with. Cleared, only the "
                "outline is drawn."
            )
        )

    def _add_onion_rows(self, layout) -> None:
        _add_section(layout, "Onion skin")

        onion_count_row = QHBoxLayout()
        onion_count_row.addWidget(QLabel("Onion skin frames:"))
        self.onion_before_box = self._onion_spin(
            "before", MIN_ONION_COUNT, MAX_ONION_COUNT, " before"
        )
        onion_count_row.addWidget(self.onion_before_box)
        self.onion_after_box = self._onion_spin(
            "after", MIN_ONION_COUNT, MAX_ONION_COUNT, " after"
        )
        onion_count_row.addWidget(self.onion_after_box)
        onion_count_row.addStretch(1)
        layout.addLayout(onion_count_row)

        onion_opacity_row = QHBoxLayout()
        onion_opacity_row.addWidget(QLabel("Onion skin opacity:"))
        self.onion_opacity_box = self._onion_spin(
            "opacity", MIN_ONION_OPACITY, MAX_ONION_OPACITY, "%"
        )
        onion_opacity_row.addWidget(self.onion_opacity_box)
        onion_opacity_row.addStretch(1)
        layout.addLayout(onion_opacity_row)

        self.onion_tint_box = QCheckBox(
            "Tint onion skin frames: warm before, cool after"
        )
        self.onion_tint_box.setChecked(self._window.onion_preference("tint"))
        self.onion_tint_box.toggled.connect(
            lambda on: self._on_onion_changed("tint", on)
        )
        layout.addWidget(self.onion_tint_box)
        self.onion_wrap_box = QCheckBox("Wrap the onion skin around the loop")
        self.onion_wrap_box.setChecked(self._window.onion_preference("wrap"))
        self.onion_wrap_box.toggled.connect(
            lambda on: self._on_onion_changed("wrap", on)
        )
        layout.addWidget(self.onion_wrap_box)
        layout.addWidget(
            _note(
                "In Frame View, View > Animation > Onion Skin shows "
                "neighbouring frames under the current one, the nearest at "
                "this opacity, each farther one fainter. Wrap joins the ends. "
                "Very large images show fewer."
            )
        )

    def _onion_spin(self, name: str, low: int, high: int, suffix: str) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setSuffix(suffix)
        box.setValue(self._window.onion_preference(name))
        box.valueChanged.connect(lambda value: self._on_onion_changed(name, value))
        return box

    def _on_onion_changed(self, name: str, value) -> None:
        self._window.set_onion_preference(name, value)
        if isinstance(value, bool):
            shown = "on" if value else "off"
        elif name == "opacity":
            shown = f"{value}%"
        else:
            shown = str(value)
        self._report(f"Onion skin {name}: {shown}")

    def _on_window_theme_changed(self, name: str) -> None:
        self._window.set_window_theme(name)
        self._sync_theme_file_buttons()
        self._report(f"Theme: {themes.by_name(name).label}")

    def _on_zoom_interpolation_changed(self) -> None:
        mode = self.zoom_interpolation_combo.currentData()
        self._window.set_zoom_interpolation(mode)
        self._report(f"Zoom smoothing: {mode.capitalize()}")

    def _on_open_tagged_profile_changed(self) -> None:
        self._window.set_open_tagged_profile(self.open_tagged_profile_combo.currentData())
        self._report(
            "Images tagged with another colour profile: "
            f"{self.open_tagged_profile_combo.currentText()}"
        )

    def _on_open_zoom_mode_changed(self) -> None:
        mode = self.open_zoom_mode_combo.currentData()
        self._window.set_open_zoom_mode(mode)
        self._report(f"Open new documents at: {self.open_zoom_mode_combo.currentText()}")

    def _on_tool_icon_size_changed(self) -> None:
        size = self.tool_icon_size_combo.currentData()
        self._window.set_tool_icon_size(size)
        self._report(f"Tool icon size: {self.tool_icon_size_combo.currentText()}")

    def _on_thumbnail_size_changed(self) -> None:
        box = self.thumbnail_size_box.value()
        self._window.set_document_thumbnail_size(box)
        self._report(f"Document strip thumbnail size: {box}px")

    def _on_favourite_rows_changed(self) -> None:
        rows = self.favourite_rows_box.value()
        self._window.set_favourite_rows(rows)
        self._report(f"Favourite palette rows: {rows}")

    def _on_favourite_columns_changed(self) -> None:
        columns = self.favourite_columns_box.value()
        self._window.set_favourite_columns(columns)
        self._report(
            "Favourite palette columns: "
            + (self.favourite_columns_box.specialValueText() if not columns else str(columns))
        )

    def show_favourite_rows(self, rows: int) -> None:
        """Show `rows`, set from outside (a drag of the strip's handle),
        without writing it back."""
        box = self.favourite_rows_box
        if box.value() != rows:
            box.blockSignals(True)
            try:
                box.setValue(rows)
            finally:
                box.blockSignals(False)

    def _layer_thumbnail_box_value(self, box: int) -> int:
        """The spin box value for a stored size: Off is its minimum."""
        if box == LAYER_THUMBNAILS_OFF:
            return self.layer_thumbnail_size_box.minimum()
        return box

    @property
    def layer_thumbnail_size(self) -> int:
        """The size the spin box is showing, with Off as 0."""
        box = self.layer_thumbnail_size_box
        return LAYER_THUMBNAILS_OFF if box.value() == box.minimum() else box.value()

    def _on_layer_thumbnail_size_changed(self) -> None:
        box = self.layer_thumbnail_size
        self._window.set_layer_thumbnail_size(box)
        shown = "Off" if box == LAYER_THUMBNAILS_OFF else f"{box}px"
        self._report(f"Layers panel thumbnail size: {shown}")

    def _refresh_wash_button(self) -> None:
        """Show the current colour on the swatch, or say there is none.

        The colour is painted through a stylesheet, which is also why the text
        is set to contrast by hand: a stylesheet background overrides the
        palette entirely, so a widget styled this way stops participating in
        the theme's own foreground choice.
        """
        colour = self._window.selection_shade_colour
        parsed = QColor(colour) if colour else QColor()
        if not colour or not parsed.isValid():
            self.wash_button.setText(NO_WASH_TEXT)
            self.wash_button.setStyleSheet("")
            return
        self.wash_button.setText(parsed.name())
        paint_swatch_button(self.wash_button, (*parsed.getRgb()[:3], 255))

    def _choose_wash_colour(self) -> None:
        current = QColor(self._window.selection_shade_colour or "#ffffff")
        chosen = QColorDialog.getColor(current, self, "Selection tint")
        if chosen.isValid():
            self._set_wash_colour(chosen.name())

    def _set_wash_colour(self, colour: str) -> None:
        self._window.set_selection_shade_colour(colour)
        self._refresh_wash_button()
        self._report(
            "Selection tint cleared" if not colour else f"Selection tint: {colour}"
        )

    def _refresh_default_colour_buttons(self) -> None:
        """Show each default colour on its own swatch, the same way the wash
        button does. Always a real colour here though, so unlike that one
        this has no "none" state to show instead.

        **Read through `parse_hex_input`, not `QColor(str)`.** These carry an
        alpha digit and `parse_hex_input` reads it as RRGGBBAA, the same
        order the Colours panel's own hex box uses. Qt's own string
        constructor expects `#AARRGGBB` for an eight-digit value, alpha
        *first*, so handing it this module's string the wrong order parses
        without error and produces the wrong colour, silently.
        """
        for button, colour in (
            (self.default_primary_button, self._window.default_primary_colour),
            (self.default_secondary_button, self._window.default_secondary_colour),
        ):
            red, green, blue, alpha = parse_hex_input(colour)
            button.setText(f"{red:02X}{green:02X}{blue:02X}{alpha:02X}")
            paint_swatch_button(button, (red, green, blue, alpha))

    def _choose_default_primary_colour(self) -> None:
        """The same picker the swatches use, since this sets what they reset to."""
        chosen = ask_colour(
            self,
            parse_hex_input(self._window.default_primary_colour),
            "Default primary colour",
            swatches=self._window.colour_swatches(),
        )
        if chosen is not None:
            hex8 = _hex8(QColor(*chosen))
            self._window.set_default_primary_colour(f"#{hex8}")
            self._refresh_default_colour_buttons()
            self._report(f"Default colours: primary #{hex8}")

    def _choose_default_secondary_colour(self) -> None:
        chosen = ask_colour(
            self,
            parse_hex_input(self._window.default_secondary_colour),
            "Default secondary colour",
            swatches=self._window.colour_swatches(),
        )
        if chosen is not None:
            hex8 = _hex8(QColor(*chosen))
            self._window.set_default_secondary_colour(f"#{hex8}")
            self._refresh_default_colour_buttons()
            self._report(f"Default colours: secondary #{hex8}")

    def showEvent(self, event) -> None:
        """Restate what can have changed in the window since this was closed.

        **The dialog is built once and reused**, so that reopening it does not
        lose which tab the user was on, which means anything on it that
        depends on main-window state goes stale the moment it is closed.
        Exactly one control does: `Load From Toolbar` acts on whichever tool
        the window has selected, and the user is free to change that between
        one opening and the next.

        Measured before this existed: open Preferences on the Pencil, close it,
        pick Move, reopen: the button stayed enabled and reported "Defaults
        loaded from the Move Selection toolbar" having promoted nothing.

        `_refresh_load_button` rather than the whole page: every other control
        but one is written *through* this dialog, so nothing else can have
        moved underneath it, and the narrow call is what says so. The one is
        the favourite rows, which dragging the strip's handle also sets; the
        window pushes that into this dialog as it happens
        (`show_favourite_rows`), open or closed, so there is nothing for this
        to restate. A settings import is the other change from outside, and it
        replaces the dialog rather than refreshing it (`_on_import_settings`).

        The Keybinds filter is cleared on reopening too, so a filter typed last
        time cannot leave the table looking short of commands. A spontaneous
        show (restored from minimised) is the same opening and keeps it.
        """
        self._refresh_load_button()
        if not event.spontaneous():
            self.keybind_filter_edit.clear()
        super().showEvent(event)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _build_tools_tab(self) -> QWidget:
        """Every tool option's default, the shared selection mode, and which
        tool the program opens on.

        **Transcribed from the Keybinds tab**, structure and reasons alike, so
        the two pages read as one program: a scroll area over a grid, bold
        rich-text section headers, sunken dividers between sections, and the
        scroll area kept by name so a test can measure its viewport.

        **Sections are generated from `TOOL_CLASSES`**, the same anti-drift
        argument that generates the Keybinds rows from the registry: a tool
        cannot gain an option without gaining a row here.

        **Only tools that own something get a section.** Six of the
        twenty-four own no options at all, and six headers with nothing under
        them would read as a broken page rather than as an honest one; a note under the
        grid names them, which also shows the page is generated rather than
        curated.

        **The rows show the stored default, never `option_state`.** The strip
        reads the effective value because it paints with it: the Brush's
        edge is forced to Stipple on an indexed document. This page has no
        document and is editing what the tool *starts* at, so an effective
        value here would be the wrong number with no way for the user to tell.
        """
        from daubed.tools import TOOL_CLASSES
        from daubed.tools.defaults import owned_options, selection_tools, shared_options

        tab = QWidget()
        outer = QVBoxLayout(tab)
        outer.addWidget(
            _note(
                "What each tool starts with each session. A change on the "
                "toolbar lasts until you quit; set it here, or use Load From "
                "Toolbar, to keep it."
            )
        )

        startup_row = QHBoxLayout()
        startup_row.addWidget(QLabel("Tool selected at startup:"))
        self.startup_tool_combo = QComboBox()
        self._fill_startup_tools()
        self.startup_tool_combo.currentIndexChanged.connect(
            self._on_startup_tool_changed
        )
        startup_row.addWidget(self.startup_tool_combo)
        startup_row.addStretch(1)
        outer.addLayout(startup_row)

        self.view_tools_box = QCheckBox("Show Pan and Zoom in the Tools panel")
        self.view_tools_box.setChecked(self._window.show_view_tools)
        self.view_tools_box.toggled.connect(self._on_view_tools_toggled)
        outer.addWidget(self.view_tools_box)
        outer.addWidget(
            _note(
                "Middle-drag pans and Ctrl+wheel zooms from any tool either "
                "way."
            )
        )

        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Large tool size step:"))
        self.tool_size_step_box = QSpinBox()
        self.tool_size_step_box.setRange(MIN_TOOL_SIZE_STEP, MAX_TOOL_SIZE_STEP)
        self.tool_size_step_box.setValue(self._window.tool_size_step)
        self.tool_size_step_box.setToolTip(
            "How much Decrease and Increase Tool Size by Step (Ctrl+[ and Ctrl+] "
            "by default) change the active tool's size per press."
        )
        self.tool_size_step_box.valueChanged.connect(self._on_tool_size_step_changed)
        step_row.addWidget(self.tool_size_step_box)
        step_row.addStretch(1)
        outer.addLayout(step_row)

        # One app-wide row, not a tool option: Select Bounds and Move share it.
        aspect_row = QHBoxLayout()
        aspect_row.addWidget(QLabel(f"{SHIFT_ASPECT_OPTION.label}:"))
        self.shift_aspect_combo = self._field_for_option(
            SHIFT_ASPECT_OPTION, self._window.shift_resize_aspect
        )
        self.shift_aspect_combo.currentIndexChanged.connect(
            lambda index: self._on_option_edited(
                self._window.set_shift_resize_aspect,
                self.shift_aspect_combo.itemData(index),
                SHIFT_ASPECT_OPTION.label,
            )
        )
        aspect_row.addWidget(self.shift_aspect_combo)
        aspect_row.addStretch(1)
        outer.addLayout(aspect_row)

        rows = QWidget()
        grid = QGridLayout(rows)
        grid.setColumnStretch(1, 1)
        row = 0
        first = True
        empty: list[str] = []

        for name, builder in TOOL_CLASSES.items():
            options = owned_options(name)
            if not options:
                empty.append(builder.title)
                continue
            row = self._add_tools_section(grid, row, builder.title, first)
            first = False
            for option in options:
                row = self._add_tool_option_row(grid, row, name, option)

        shared = shared_options()
        if shared:
            row = self._add_tools_section(grid, row, "Selection tools", first)
            for option in shared:
                row = self._add_shared_option_row(grid, row, option)
            covers = ", ".join(
                TOOL_CLASSES[name].title for name in selection_tools()
            )
            grid.addWidget(_note(f"Shared by {covers}."), row, 0, 1, 3)
            row += 1

        if empty:
            no_options = _note(f"{', '.join(empty)} have no options to set.")
            grid.addWidget(no_options, row, 0, 1, 3)
            row += 1
        grid.setRowStretch(row, 1)

        scroll = _scrolled(rows)
        outer.addWidget(scroll)
        # Kept by name for the same reason `keybind_scroll` is: how much of
        # the grid the viewport shows cannot be measured from outside without
        # a handle on the scroll area.
        self.tools_scroll = scroll

        buttons = QHBoxLayout()
        self.load_from_toolbar_button = QPushButton("Load From Toolbar")
        self.load_from_toolbar_button.setToolTip(
            "Make the current tool's toolbar values its defaults."
        )
        self.load_from_toolbar_button.clicked.connect(self._load_from_toolbar)
        buttons.addWidget(self.load_from_toolbar_button)
        self.reset_tools_button = QPushButton("Reset All to Defaults")
        self.reset_tools_button.clicked.connect(self.reset_all_tool_defaults)
        buttons.addWidget(self.reset_tools_button)
        outer.addLayout(buttons)
        self._refresh_load_button()
        return tab

    @staticmethod
    def _add_tools_section(grid, row: int, title: str, first: bool) -> int:
        """A bold header, preceded by a divider unless it opens the page."""
        if not first:
            grid.addWidget(_divider(), row, 0, 1, 3)
            row += 1
        grid.addWidget(QLabel(f"<b>{title}</b>"), row, 0, 1, 3)
        return row + 1

    def _add_tool_option_row(self, grid, row: int, tool_name: str, option) -> int:
        """One option's label, control and Default button.

        **No Clear button**, unlike a keybind row: an option has no unbound
        state, so a Clear here would have nothing to mean.
        """
        def apply(value, t=tool_name, o=option.name):
            self._window.set_tool_option_default(t, o, value)

        grid.addWidget(QLabel(option.label), row, 0)
        field = self._field_for_option(
            option,
            self._window.tool_option_default(tool_name, option.name),
            lambda value: self._on_option_edited(apply, value, option.label),
        )
        grid.addWidget(field, row, 1)

        if option.is_built:
            self._tool_option_fields[(tool_name, option.name)] = field
            self._wire_option_row(grid, row, field, option, apply)
        return row + 1

    def _add_shared_option_row(self, grid, row: int, option) -> int:
        """The combine mode: **one row, not one per selection tool.**

        The obvious implementation of this page (walk `TOOL_CLASSES` and
        render each `options_schema()`, which is exactly what the options
        strip does) would put four Mode rows here writing four copies of one
        value. `owned_options` excludes it from the per-tool loop above and
        `shared_options` hands it back once, here.
        """
        grid.addWidget(QLabel(option.label), row, 0)
        field = self._field_for_option(option, self._window.default_selection_mode)
        grid.addWidget(field, row, 1)
        self._selection_mode_field = field
        self._wire_option_row(
            grid, row, field, option, self._window.set_default_selection_mode
        )
        return row + 1

    def _wire_option_row(self, grid, row: int, field, option, apply) -> None:
        """Connect a row's control and give it a Default button.

        Both go through `apply`, so the edit path and the reset path cannot
        disagree about what a change does, the shape `_reset_keybind` uses,
        adapted for the one difference that matters here: `show_value` blocks
        signals by design, being the method the options strip uses to display
        a value *without* reporting it as an edit. So `Default` cannot work by
        driving the widget alone; it sets the widget and calls `apply` itself.
        A pleasant side effect is that `Default` lands even when the control
        already shows that value.

        A colour or palette index row arrives wired already, by the shared
        builder `_field_for_option` hands it to, so only its button is added.
        """
        if isinstance(option, _SHARED_BUILDER_OPTIONS):
            pass
        elif isinstance(option, ChoiceOption):
            field.currentIndexChanged.connect(
                lambda index, box=field: self._on_option_edited(
                    apply, box.itemData(index), option.label
                )
            )
        elif isinstance(option, BoolOption):
            field.toggled.connect(
                lambda value: self._on_option_edited(apply, value, option.label)
            )
        else:
            field.valueChanged.connect(
                lambda value: self._on_option_edited(apply, value, option.label)
            )

        default_button = QPushButton("Default")
        default_button.clicked.connect(
            lambda _checked=False: self._reset_option(field, option, apply)
        )
        grid.addWidget(default_button, row, 2)

    def _reset_option(self, field, option, apply) -> None:
        self._set_field_silently(field, option.default)
        self._on_option_edited(apply, option.default, option.label)

    def _set_field_silently(self, field, value) -> None:
        """Display a value without it reading as an edit.

        `show_value` already blocks the widget's own signals; `_applying` is
        held as well so anything reached indirectly stays quiet too.
        """
        was_applying = self._applying
        self._applying = True
        try:
            field.show_value(value)
        finally:
            self._applying = was_applying

    def _field_for_option(self, option, value, edited=None):
        """A control matching the strip's, because it is the strip's.

        The shared combo builder keeps labels, icons and item tooltips the
        same in both places. The shared controls decline unmodified letters
        so a focused field does not swallow tool shortcuts.

        The one difference: a `slider=True` option gets the strip's slider
        there but a plain spin box here, since this is a table of defaults.

        A colour or palette index goes through `field_for_option` itself,
        wired to `edited`: the number box below reads a `suffix` an index
        lacks and a `minimum` a colour lacks.
        """
        if isinstance(option, _SHARED_BUILDER_OPTIONS):
            field = field_for_option(option, value, edited or (lambda _value: None))
        elif isinstance(option, ChoiceOption):
            field = _combo_for(option, value)
        elif isinstance(option, BoolOption):
            field = OptionCheckBox()
            field.show_value(value)
        else:
            field = OptionSpinBox()
            field.setRange(option.minimum, option.maximum)
            if option.suffix:
                field.setSuffix(option.suffix)
            field.show_value(value)
        if not option.is_built:
            # The established treatment, shared with the strip: shown so a
            # deliberate gap reads as a roadmap, disabled so it cannot be set,
            # and carrying its reason on both tips. Never connected, and never
            # added to the field map.
            field.setEnabled(False)
            field.setToolTip(option.unbuilt_reason)
            field.setStatusTip(option.unbuilt_reason)
        else:
            field.setToolTip(option.tip)
            field.setStatusTip(option.tip)
        return field

    def _on_option_edited(self, apply, value, label: str) -> None:
        """Persist and apply one edited default, unless this dialog is the
        one driving the widget. `Reset All` restates every control on the
        page, and without the guard it would report once per row."""
        if self._applying:
            return
        apply(value)
        if isinstance(value, tuple):
            # A colour reads as the hex its button shows, not as a tuple.
            value = "#" + "".join(f"{int(part):02X}" for part in value)
        self._report(f"{label}: {value}")

    def _fill_startup_tools(self) -> None:
        """List every tool the panel offers, and select the stored one.

        Rebuilt when Pan and Zoom are shown or hidden, so the combo never
        offers a tool the panel is hiding.
        """
        from daubed.tools import TOOL_CLASSES
        from daubed.tools.view import VIEW_TOOL_NAMES

        offered = self._window.show_view_tools
        was_applying = self._applying
        self._applying = True
        try:
            self.startup_tool_combo.clear()
            for name, builder in TOOL_CLASSES.items():
                if name in VIEW_TOOL_NAMES and not offered:
                    continue
                self.startup_tool_combo.addItem(builder.title, name)
        finally:
            self._applying = was_applying
        self._show_startup_tool(self._window.startup_tool)

    def _on_view_tools_toggled(self, enabled: bool) -> None:
        if self._applying:
            return
        self._window.set_show_view_tools(enabled)
        self._fill_startup_tools()

    def _show_startup_tool(self, name: str) -> None:
        """Select a tool in the combo without it reading as an edit.

        Unlike `OptionComboBox.show_value`, a plain `QComboBox` has no
        signal-blocking display method of its own, so `_applying` is the whole
        guard here rather than a belt beside a brace.
        """
        was_applying = self._applying
        self._applying = True
        try:
            index = self.startup_tool_combo.findData(name)
            if index >= 0:
                self.startup_tool_combo.setCurrentIndex(index)
        finally:
            self._applying = was_applying

    def _on_startup_tool_changed(self, index: int) -> None:
        if self._applying:
            return
        name = self.startup_tool_combo.itemData(index)
        self._window.set_startup_tool(name)
        self._report(
            f"Opens on {self.startup_tool_combo.itemText(index)} next time"
        )

    def _on_tool_size_step_changed(self, step: int) -> None:
        if self._applying:
            return
        self._window.set_tool_size_step(step)
        self._report(f"Large tool size step: {step}")

    def _show_tool_size_step(self, step: int) -> None:
        was_applying = self._applying
        self._applying = True
        try:
            self.tool_size_step_box.setValue(step)
        finally:
            self._applying = was_applying

    def _refresh_load_button(self) -> None:
        """Disabled when the current tool has nothing to promote.

        A button whose effect depends on which tool is selected in a window
        the user may not be looking at has to at least refuse when there is
        nothing to do.
        """
        from daubed.tools.defaults import owned_options

        tool = self._window.canvas.tool
        promotable = tool is not None and any(
            option.is_built for option in owned_options(tool.name)
        )
        self.load_from_toolbar_button.setEnabled(bool(promotable))

    def _load_from_toolbar(self) -> None:
        """Promote the current tool's live values, then restate the page.

        **It names the tool it acted on.** This is the one control here whose
        target lives elsewhere in the program and is not visible from the
        dialog, so a silent success would leave the user unable to tell which
        tool it took.
        """
        title = self._window.load_tool_defaults_from_toolbar()
        self.refresh_tool_defaults()
        self._report(
            f"Defaults loaded from the {title} toolbar" if title
            else "No tool to load defaults from"
        )

    def reset_all_tool_defaults(self) -> None:
        """Every tool option, the shared mode, the startup tool, the large
        size step and what the Constrain key on a resize handle keeps at
        once, once the user has confirmed it.

        The question comes first and guards this slot itself, not only the
        button, so no route into the reset skips it; declined, nothing is
        touched. Applied through the window in one step and the widgets
        restated after, rather than driven one row at a time: a per-row reset
        would report once per row and would walk a half-reset store on the way.
        """
        if not confirm_bulk_reset(self, TOOLS_RESET_TITLE, TOOLS_RESET_TEXT):
            return
        self._window.reset_tool_defaults()
        self.refresh_tool_defaults()
        self._report("All tool defaults reset")

    def refresh_tool_defaults(self) -> None:
        """Re-read every control on this page from the window.

        Silent by construction: `_applying` is held for the whole sweep, so
        restating every widget on the page (each option row and the shared
        selection mode) produces no edits and no reports.
        """
        was_applying = self._applying
        self._applying = True
        try:
            for (tool_name, option_name), field in self._tool_option_fields.items():
                field.show_value(
                    self._window.tool_option_default(tool_name, option_name)
                )
            if self._selection_mode_field is not None:
                self._selection_mode_field.show_value(
                    self._window.default_selection_mode
                )
            self.shift_aspect_combo.show_value(self._window.shift_resize_aspect)
        finally:
            self._applying = was_applying
        self._show_startup_tool(self._window.startup_tool)
        self._show_tool_size_step(self._window.tool_size_step)
        self._refresh_load_button()

    # ------------------------------------------------------------------
    # Keybinds
    # ------------------------------------------------------------------

    def _build_keybinds_tab(self) -> QWidget:
        """A row per command, sectioned by the command id's prefix.

        **Every row is generated from the registry**, tools included, so a
        command cannot exist without a way to bind it. A registry entry whose
        action does not exist fails here rather than silently rendering a row
        that edits nothing: a keybind that appears to be set and does nothing
        is the failure this whole tab exists to prevent.

        The mouse wheel gets a fixed section above them. A wheel gesture has
        no `QKeySequence` to capture, so each modifier slot is a dropdown over
        the same three actions instead of a key editor. The drawing modifiers
        follow it in the same shape, a dropdown over the modifier keys.
        """
        tab = QWidget()
        outer = QVBoxLayout(tab)

        # Outside the scroll area, so it stays put while the rows scroll.
        filter_edit = QLineEdit()
        filter_edit.setPlaceholderText(command_registry.FILTER_PLACEHOLDER)
        filter_edit.setClearButtonEnabled(True)
        filter_edit.setAccessibleName("Filter key bindings")
        filter_edit.textChanged.connect(self._apply_keybind_filter)
        outer.addWidget(filter_edit)
        self.keybind_filter_edit = filter_edit

        rows = QWidget()
        grid = QGridLayout(rows)
        grid.setColumnStretch(1, 1)

        self._keybind_sections = []
        row = self._build_wheel_rows(grid)
        row = self._build_modifier_rows(grid, row)
        grid.setColumnStretch(3, 1)
        primary_title, secondary_title = QLabel("Primary"), QLabel("Secondary")
        grid.addWidget(primary_title, row, 1)
        grid.addWidget(secondary_title, row, 3)
        self._keybind_column_titles = (primary_title, secondary_title)
        row += 1
        # Named as the current section so the loop's own divider separates it
        # from the first command section.
        section = MODIFIER_SECTION_TITLE
        for command in command_registry.commands():
            if command.id not in self._window._actions:
                raise KeyError(
                    f"{command.id!r} is in the command registry but the window "
                    f"has no action for it, so its keybind row would edit "
                    f"nothing"
                )
            title = command_registry.section_of(command.id)
            if title != section:
                divider = None
                if section is not None:
                    divider = _divider()
                    grid.addWidget(divider, row, 0, 1, 6)
                    row += 1
                header = QLabel(f"<b>{title}</b>")
                grid.addWidget(header, row, 0, 1, 6)
                row += 1
                section = title
                filter_section = _FilterSection(title, [header])
                filter_section.divider = divider
                self._keybind_sections.append(filter_section)

            label = QLabel(command.listed_label)
            # A macro title is typed by the user, so `<b>x</b>` must not render as markup.
            label.setTextFormat(Qt.PlainText)
            grid.addWidget(label, row, 0)
            self._keybind_labels[command.id] = label

            row_widgets = [label]
            edits = []
            for slot, slot_name in enumerate(("primary", "secondary")):
                edit = QKeySequenceEdit(
                    QKeySequence(self._window._keybinds[command.id][slot])
                )
                edit.setAccessibleName(f"{command.listed_label} {slot_name} key")
                inner = edit.findChild(QLineEdit)
                if inner is not None:
                    inner.setAlignment(Qt.AlignCenter)
                edit.setMinimumWidth(edit.fontMetrics().horizontalAdvance("Ctrl+Shift+Tab") + 24)
                edit.keySequenceChanged.connect(
                    lambda sequence, cid=command.id, s=slot:
                    self._on_keybind_changed(cid, s, sequence)
                )
                grid.addWidget(edit, row, 1 + slot * 2)
                clear_button = QToolButton()
                clear_button.setIcon(icons.icon("strip-close"))
                clear_button.setToolTip(f"Clear {slot_name} key")
                clear_button.setAccessibleName(f"Clear {slot_name} key")
                clear_button.clicked.connect(edit.clear)
                grid.addWidget(clear_button, row, 2 + slot * 2)
                edits.append(edit)
                row_widgets += [edit, clear_button]
            self._keybind_edits[command.id] = tuple(edits)

            default_button = QPushButton("Default")
            default_button.setToolTip("Default: " + (
                command_registry.describe_keys(command_registry.default_for(command.id))
                or "unbound"
            ))
            default_button.clicked.connect(
                lambda _checked=False, cid=command.id: self._reset_keybind(cid)
            )
            grid.addWidget(default_button, row, 5)
            row_widgets.append(default_button)
            self._keybind_sections[-1].rows.append((
                lambda text, live, cid=command.id, t=title:
                command_registry.row_matches(text, t, live[cid]),
                tuple(row_widgets),
            ))
            row += 1

        grid.setRowStretch(row, 1)

        scroll = _scrolled(rows)
        outer.addWidget(scroll)
        # Kept rather than dropped into the layout unnamed: how much of this
        # grid the viewport actually shows is the thing worth pinning, and it
        # cannot be measured from outside without a handle on the scroll area.
        self.keybind_scroll = scroll

        reset_all = QPushButton("Reset All to Defaults")
        reset_all.clicked.connect(self.reset_all_keybinds)
        outer.addWidget(reset_all)
        self.reset_all_button = reset_all
        self._refresh_cycle_hints()
        return tab

    def rebuild_keybinds_tab(self) -> None:
        """Rebuild the Keybinds tab from the registry as it is now, in place.

        The dialog is built once and kept, and the macro rows change while it
        lives (a macro recorded, renamed or deleted with Preferences open), so
        its rows would otherwise name titles that have moved and miss macros
        that are new. The page shown and the scroll position are kept.
        """
        index = self.tabs.indexOf(self._keybinds_tab)
        current = self.tabs.currentIndex()
        scrolled = self.keybind_scroll.verticalScrollBar().value()
        filter_text = self.keybind_filter_edit.text()
        self._keybind_labels.clear()
        self._keybind_edits.clear()
        self._wheel_combos.clear()
        self.constrain_combo = None
        old = self._keybinds_tab
        self._keybinds_tab = self._build_keybinds_tab()
        self.tabs.removeTab(index)
        self.tabs.insertTab(index, self._keybinds_tab, "Keybinds")
        self.tabs.setCurrentIndex(current)
        old.deleteLater()
        self.keybind_filter_edit.setText(filter_text)
        # Laid out now, so the new scroll area has a range to restore into.
        self._keybinds_tab.layout().activate()
        self.keybind_scroll.widget().adjustSize()
        self.keybind_scroll.verticalScrollBar().setValue(scrolled)

    def _build_wheel_rows(self, grid: QGridLayout) -> int:
        """The wheel section's header, rows and note; returns the next free row.

        The combo spans both key columns: a wheel slot always holds one of
        the wheel actions, so there is no cleared state for a Clear button.
        """
        header = QLabel(f"<b>{WHEEL_SECTION_TITLE}</b>")
        grid.addWidget(header, 0, 0, 1, 6)
        section = _FilterSection(WHEEL_SECTION_TITLE, [header])
        self._keybind_sections.append(section)
        row = 1
        current = self._window.wheel_bindings
        for slot, title in WHEEL_SLOT_LABELS.items():
            slot_label = QLabel(title)
            grid.addWidget(slot_label, row, 0)

            combo = QComboBox()
            for action in WHEEL_ACTIONS:
                combo.addItem(WHEEL_ACTION_LABELS[action], action)
            combo.setCurrentIndex(combo.findData(current[slot]))
            combo.currentIndexChanged.connect(
                lambda _index, s=slot: self._on_wheel_binding_changed(s)
            )
            grid.addWidget(combo, row, 1, 1, 4)
            self._wheel_combos[slot] = combo

            default_button = QPushButton("Default")
            default_button.clicked.connect(
                lambda _checked=False, s=slot: self._reset_wheel_binding(s)
            )
            grid.addWidget(default_button, row, 5)
            # Matched on the action the combo shows now, the wheel's "key text".
            section.rows.append((
                lambda text, _live, s=slot, t=title: command_registry.filter_matches(
                    text, WHEEL_SECTION_TITLE, t, self._wheel_combos[s].currentText()
                ),
                (slot_label, combo, default_button),
            ))
            row += 1

        note = QLabel(
            "Two modifiers may do the same thing. Any other combination, "
            "such as Ctrl + Alt + Wheel, always scrolls vertically."
        )
        note.setWordWrap(True)
        grid.addWidget(note, row, 0, 1, 6)
        section.chrome.append(note)
        self.wheel_note = note
        return row + 1

    def _build_modifier_rows(self, grid: QGridLayout, row: int) -> int:
        """The Drawing modifiers section from `row`; returns the next free row.

        One row today, the Constrain key, laid out like a wheel row: a combo
        over the three modifiers and a Default button, never cleared.
        """
        divider = _divider()
        grid.addWidget(divider, row, 0, 1, 6)
        header = QLabel(f"<b>{MODIFIER_SECTION_TITLE}</b>")
        grid.addWidget(header, row + 1, 0, 1, 6)
        section = _FilterSection(MODIFIER_SECTION_TITLE, [header])
        section.divider = divider
        self._keybind_sections.append(section)
        row += 2

        label = QLabel(CONSTRAIN_ROW_LABEL)
        label.setToolTip(CONSTRAIN_TOOLTIP)
        grid.addWidget(label, row, 0)
        combo = QComboBox()
        for name in CONSTRAIN_MODIFIERS:
            combo.addItem(settings_transfer.CONSTRAIN_LABELS[name], name)
        combo.setCurrentIndex(combo.findData(self._window.constrain_modifier))
        combo.setToolTip(CONSTRAIN_TOOLTIP)
        combo.setAccessibleName("Constrain key")
        combo.currentIndexChanged.connect(lambda _index: self._on_constrain_changed())
        grid.addWidget(combo, row, 1, 1, 4)
        self.constrain_combo = combo

        default_button = QPushButton("Default")
        labels = settings_transfer.CONSTRAIN_LABELS
        default_button.setToolTip(f"Default: {labels[DEFAULT_CONSTRAIN_MODIFIER]}")
        default_button.clicked.connect(self._reset_constrain)
        grid.addWidget(default_button, row, 5)
        section.rows.append((
            lambda text, _live: command_registry.filter_matches(
                text, MODIFIER_SECTION_TITLE, CONSTRAIN_ROW_LABEL,
                self.constrain_combo.currentText(),
            ),
            (label, combo, default_button),
        ))
        return row + 1

    def _on_constrain_changed(self) -> None:
        if self._applying:
            return
        name = self.constrain_combo.currentData()
        self._window.set_constrain_modifier(name)
        self._report(f"{CONSTRAIN_ROW_LABEL}: {settings_transfer.CONSTRAIN_LABELS[name]}")

    def _set_constrain_silently(self, name: str) -> None:
        was_applying = self._applying
        self._applying = True
        try:
            self.constrain_combo.setCurrentIndex(self.constrain_combo.findData(name))
        finally:
            self._applying = was_applying

    def _reset_constrain(self) -> None:
        """Through the widget, like `_reset_wheel_binding`."""
        self.constrain_combo.setCurrentIndex(
            self.constrain_combo.findData(DEFAULT_CONSTRAIN_MODIFIER)
        )

    def _on_wheel_binding_changed(self, slot: str) -> None:
        """Persist and apply a wheel slot. Nothing is refused: two slots
        sharing an action still leaves each modifier meaning exactly one thing."""
        if self._applying:
            return
        action = self._wheel_combos[slot].currentData()
        self._window.set_wheel_binding(slot, action)
        self._report(f"{WHEEL_SLOT_LABELS[slot]}: {WHEEL_ACTION_LABELS[action]}")

    def _set_combo_silently(self, slot: str, action: str) -> None:
        """Drive a wheel row's combo without it reading as an edit."""
        combo = self._wheel_combos[slot]
        was_applying = self._applying
        self._applying = True
        try:
            combo.setCurrentIndex(combo.findData(action))
        finally:
            self._applying = was_applying

    def _reset_wheel_binding(self, slot: str) -> None:
        """Put a wheel row back to its shipped default, through the widget,
        like `_reset_keybind`."""
        combo = self._wheel_combos[slot]
        combo.setCurrentIndex(combo.findData(DEFAULT_WHEEL_BINDINGS[slot]))

    def _apply_keybind_filter(self, text: str) -> None:
        """Hide the rows the filter box rules out, and any section left empty.

        Commands match by `command_registry.row_matches`, the rule Help >
        Keyboard Shortcuts uses, so the same text narrows both to the same
        commands. **Hiding is display only**: a hidden row keeps its editor,
        and Reset All and a refusal still reach it.

        Applied when the text changes, not after each edit, so a row does not
        vanish under the user the moment they rebind it out of the filter.
        """
        live = {
            row.id: row
            for section in command_registry.shortcut_rows(self._window._keybinds)
            for row in section.rows
        }
        any_shown = False
        any_command_shown = False
        for section in self._keybind_sections:
            section_shown = False
            for match, widgets in section.rows:
                shown = match(text, live)
                for widget in widgets:
                    widget.setVisible(shown)
                section_shown = section_shown or shown
            for widget in section.chrome:
                widget.setVisible(section_shown)
            if section.divider is not None:
                section.divider.setVisible(section_shown and any_shown)
            any_shown = any_shown or section_shown
            if section.title not in (WHEEL_SECTION_TITLE, MODIFIER_SECTION_TITLE):
                any_command_shown = any_command_shown or section_shown
        for widget in self._keybind_column_titles:
            widget.setVisible(any_command_shown)

    def _refresh_cycle_hints(self) -> None:
        """Say under a row's name which commands share its key, if any.

        Four Tools rows all showing `S` is the one place in this tab where an
        identical key is deliberate rather than the clash the editor refuses,
        and nothing else on the row can tell the two apart. Recomputed after
        every change, because a row rebound away has to lose the hint.

        Rich text rather than a second widget, matching the `<b>` section
        headers this tab already uses, so no palette or stylesheet work is
        needed to make it read as secondary.

        **Only a row carrying the hint is rich text, and its names are
        escaped.** Every other row is plain text, because a macro title is
        typed by the user and `<b>x</b>` must read as those eight characters.
        The format is set with the text each time since the same label moves
        between the two as keys change, and the rich branch names `RichText`
        outright: escaped text has no tags left, so `AutoText` would take it
        for plain and show `&lt;` literally.
        """
        table = command_registry.by_id()
        partners = command_registry.cycle_partners(self._window._keybinds)
        for command_id, label in self._keybind_labels.items():
            name = table[command_id].listed_label
            with_others = partners.get(command_id, ())
            if with_others:
                names = "<br>".join(
                    html.escape(key) + " cycles with " + ", ".join(
                        html.escape(command_registry.short_label(other)) for other in others
                    ) for key, others in with_others
                )
                label.setTextFormat(Qt.RichText)
                label.setText(
                    f"{html.escape(name)}<br><small>{names}</small>"
                )
            else:
                label.setTextFormat(Qt.PlainText)
                label.setText(name)

    def _on_keybind_changed(self, command_id: str, slot: int, sequence: QKeySequence) -> None:
        """Persist and apply an edited binding, unless it is already taken."""
        if self._applying:
            return
        text = sequence.toString()
        pair = list(self._window._keybinds[command_id])
        pair[slot] = text
        self._apply_row(command_id, tuple(pair), edited_slot=slot)

    def _apply_row(self, command_id, pair, *, edited_slot=None) -> None:
        holder = command_registry.conflicts_with(
            command_id, pair, self._window._keybinds
        )
        if holder is not None:
            if holder[0] == command_id and edited_slot is not None:
                holder = command_id, 1 - edited_slot
            self._refuse(command_id, pair, holder)
            return
        if edited_slot is None:
            self._window.set_keybinds(command_id, pair)
        else:
            self._window.set_keybind(command_id, edited_slot, pair[edited_slot])
        # The live row, not `pair`: freeing a key can bring a default back.
        pair = self._window._keybinds[command_id]
        self._set_edit_silently(command_id, pair)
        self._refresh_cycle_hints()
        self._report(
            f"{command_registry.by_id()[command_id].listed_label}: "
            f"{command_registry.describe_keys(pair) or 'unbound'}"
        )

    def show_keybinds(self, command_ids) -> None:
        """Show the window's live keys on these rows, as a change made
        elsewhere (a default coming back) left them."""
        for command_id in command_ids:
            self._set_edit_silently(command_id, self._window._keybinds[command_id])
        self._refresh_cycle_hints()

    def _refuse(self, command_id, pair, holder) -> None:
        """Put the old binding back and say which command already holds it.

        **Naming the holder is the point.** A refusal the user cannot act on
        is barely better than the ambiguity it is preventing: without the name
        there is nothing to do except try keys until one is accepted.
        """
        self._set_edit_silently(command_id, self._window._keybinds[command_id])
        other_id, slot = holder
        other = command_registry.by_id()[other_id].listed_label
        slot_name = ("primary", "secondary")[slot]
        text = pair[1] if other_id == command_id else self._window._keybinds[other_id][slot]
        reason = (f"{text} is already this command's {slot_name} key" if other_id == command_id
                  else f"{text} is already the {slot_name} key for {other}")
        QMessageBox.warning(
            self,
            "Key already in use",
            f"{reason}.\n\n"
            f"Two commands sharing a key make both of them stop working, so "
            f"this binding was not changed. Clear it from {other} first.",
        )
        self._report(reason)

    def _set_edit_silently(self, command_id: str, pair: tuple[str, str]) -> None:
        """Drive a row's widget without it reading as an edit."""
        edits = self._keybind_edits.get(command_id)
        if edits is None:
            return
        self._applying = True
        try:
            for edit, sequence in zip(edits, pair):
                edit.setKeySequence(QKeySequence(sequence))
        finally:
            self._applying = False

    def _reset_keybind(self, command_id: str) -> None:
        """Put a row back to its shipped default.

        Checked as a whole pair, through the same path as an edit, so one
        slot's old value cannot refuse the other slot's restored default.
        """
        self._apply_row(command_id, command_registry.default_for(command_id))

    def reset_all_keybinds(self) -> None:
        """Every available command, wheel slot and the Constrain key back to
        its default, in one step, once the user has confirmed it.

        One question covers keys and wheel together, asked before anything
        changes and from this slot rather than the button, so every route in
        is guarded. The rows are read only after the answer, since the box
        runs an event loop in which the macro rows can change.

        Applied directly rather than by driving each widget: one row at a time
        would run the conflict check against a half-reset table, where a
        default can legitimately collide with a custom binding that is about
        to be reset away. The wheel rows follow the same path for uniformity.
        """
        if not confirm_bulk_reset(self, KEYBINDS_RESET_TITLE, KEYBINDS_RESET_TEXT):
            return
        for command in command_registry.commands():
            pair = command_registry.default_for(command.id)
            self._window.set_keybinds(command.id, pair)
            self._set_edit_silently(command.id, pair)
        for slot, action in DEFAULT_WHEEL_BINDINGS.items():
            self._window.set_wheel_binding(slot, action)
            self._set_combo_silently(slot, action)
        self._window.set_constrain_modifier(DEFAULT_CONSTRAIN_MODIFIER)
        self._set_constrain_silently(DEFAULT_CONSTRAIN_MODIFIER)
        self._refresh_cycle_hints()
        self._report("All key, wheel and modifier bindings reset to defaults")

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _report(self, message: str) -> None:
        """Say what happened in the window's status bar.

        The dialog is modeless and sits beside the window, so the window's own
        status bar is where a change is most likely to be seen, and it is
        the same place every other command in the program reports.
        """
        # Through the window rather than straight at the bar, so these
        # messages are elided to fit and carry their full text as a tooltip
        # like every other one. Called outright rather than through a
        # `getattr` guard: an optional hook is how a caller silently keeps the
        # old behaviour forever, and every window this dialog is ever given is
        # a real one.
        self._window._show_status_message(message, 4000)
