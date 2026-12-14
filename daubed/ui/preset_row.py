"""The parameter dialog's preset row: a combo of named looks and a Presets
menu, shown only for an operation that sets `Operation.presets`.

**The row knows presets, not options.** Choosing one hands its values to the
dialog's `apply_values` callback, and the dialog decides what each value
does to its fields (`OperationDialog._apply_preset`). Saving reads the
dialog's values through `current_values`. So the row works for any
operation that opts in, and stays out of `follow_edit` and field undo.

**The combo names the preset the dialog matches, else "Custom".** `sync`
is called after every edit. Keep the explicitly chosen entry while it
matches, then prefer the most specific user match before any factory match.
A factory look compares only the keys it holds that apply to this document
kind. Hiding a field because of another setting does not make it inapplicable:
its stored value can become visible again without the user choosing another look.

**One name, one user file**, for Save and Import alike: a name that is
already taken asks before replacing, never adds a second row reading the
same. A file that cannot be read stays on the list, greyed, with the
reason on its tooltip, so a broken preset is visible rather than missing.
Factory looks have their own IDs and a visible marker. They are never files,
so a user can save a copy under even the same name without replacing a look.

**A gradient preset shows a swatch**, asked of `Operation.preset_swatch`, so
the row still knows nothing of what a value means. The picture is drawn by the
same core function as the stops editor's bar, so the two cannot disagree.

**Every prompt is a module-level function**, for `ui/prompts.py`'s reason:
the test suite patches each one here rather than `QMessageBox` wholesale,
since an unanswered box under the `offscreen` platform aborts the process.

`PRESET_IMPORTERS` maps an operation name to its foreign preset readers, one
per file suffix, so one Import Presets action takes a mixed batch. It lives
here, in `ui/`, for `custom_dialogs.py`'s reason: `ops/` may name a dialog but
never reach one, and it imports nothing from `io/` either.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PyQt5.QtCore import QRectF, QSize, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QIcon, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QToolButton,
    QWidget,
)

from daubed import preset_store
from daubed.io.ggr_gradient import read_ggr_gradient
from daubed.io.pdn_gradient import read_pdn_gradient
from daubed.io.svg_gradient import read_svg_gradients
from daubed.ui.gradient_stops_field import paint_checker, ramp_strip
from daubed.ui.option_fields import OptionComboBox


def _read_pdn(path) -> tuple[list, list]:
    return [(Path(path).stem, read_pdn_gradient(path))], []


def _read_ggr(path) -> tuple[list, list]:
    return [read_ggr_gradient(path)], []


#: An operation name to `{suffix: (file dialog label, reader)}`. `reader(path)`
#: returns `(presets, refused)`: `presets` a list of `(name, values)`, and
#: `refused` a list of `(name, reason)` for parts of the file it could not
#: use. It raises `ValueError` or `OSError` when none of the file can be used.
PRESET_IMPORTERS = {
    "gradient_map": {
        ".xml": ("Paint.NET gradient presets", _read_pdn),
        ".ggr": ("GIMP gradients", _read_ggr),
        ".svg": ("SVG gradients", read_svg_gradients),
    },
}

CUSTOM = "Custom"
CUSTOM_KEY = ""
FAILED_PREFIX = "(couldn't load) "
FACTORY_SUFFIX = " (factory)"

#: What an import does with names that are already taken.
REPLACE = "replace"
SKIP = "skip"
CANCEL = "cancel"

#: The combo's width in characters, whatever the longest name.
COMBO_CHARACTERS = 16

#: A preset's picture in the combo, in pixels.
SWATCH_SIZE = QSize(32, 12)


def swatch_icon(ramp) -> QIcon:
    """A `(256, 4)` ramp at `SWATCH_SIZE`, over the bar's checkerboard where
    it is translucent."""
    image = QImage(SWATCH_SIZE, QImage.Format_RGB32)
    rect = QRectF(image.rect())
    alpha = bool((ramp[:, 3] < 255).any())
    painter = QPainter(image)
    if alpha:
        paint_checker(painter, rect)
    painter.drawImage(rect, ramp_strip(ramp, alpha))
    painter.end()
    return QIcon(QPixmap.fromImage(image))


def import_filter(importers: dict) -> str:
    """A file dialog filter: every suffix at once, then one entry per format."""
    every = " ".join(f"*{suffix}" for suffix in importers)
    each = [f"{label} (*{suffix})" for suffix, (label, _reader) in importers.items()]
    return ";;".join((f"Preset files ({every})", *each))


def ask_preset_name(parent) -> str | None:
    """The name to save the current values under, or None on Cancel."""
    name, accepted = QInputDialog.getText(parent, "Save preset", "Name this preset:")
    return name if accepted else None


def confirm_replace(parent, name: str) -> bool:
    """Whether to replace the preset already called `name`."""
    answer = QMessageBox.question(
        parent,
        "Replace preset",
        f'A preset called "{name}" already exists. Replace it?',
        QMessageBox.Yes | QMessageBox.Cancel,
        QMessageBox.Cancel,
    )
    return answer == QMessageBox.Yes


def confirm_delete(parent, name: str) -> bool:
    """Whether to delete the preset called `name`. Its file is removed."""
    answer = QMessageBox.question(
        parent,
        "Delete preset",
        f'Delete the preset "{name}"? Its file is removed.',
        QMessageBox.Yes | QMessageBox.Cancel,
        QMessageBox.Cancel,
    )
    return answer == QMessageBox.Yes


def ask_import_conflict(parent, names: list[str]) -> str:
    """`REPLACE`, `SKIP` or `CANCEL` for an import whose `names` are taken.
    Anything but the two named buttons, Esc included, is Cancel."""
    box = QMessageBox(parent)
    box.setWindowTitle("Import presets")
    listed = "\n".join(f"  {name}" for name in names)
    box.setText(f"These presets already exist:\n{listed}\nReplace them?")
    replace = box.addButton("Replace", QMessageBox.AcceptRole)
    skip = box.addButton("Skip", QMessageBox.RejectRole)
    box.addButton(QMessageBox.Cancel)
    box.exec_()
    clicked = box.clickedButton()
    if clicked is replace:
        return REPLACE
    if clicked is skip:
        return SKIP
    return CANCEL


def choose_import_files(parent, file_filter: str) -> list[str]:
    """The files chosen to import, or an empty list on Cancel."""
    paths, _filter = QFileDialog.getOpenFileNames(parent, "Import presets", "", file_filter)
    return list(paths)


def show_import_summary(parent, imported: int, failures: list[tuple[str, str]]) -> None:
    """Say how many presets an import added, and each file that failed."""
    count = "1 preset" if imported == 1 else f"{imported} presets"
    text = f"Imported {count}."
    if failures:
        lines = "\n".join(f"{name}: {reason}" for name, reason in failures)
        text += f"\n\nThese files could not be imported:\n{lines}"
    QMessageBox.information(parent, "Import presets", text)


def show_error(parent, text: str) -> None:
    """An OK-only box for a preset file that could not be written."""
    QMessageBox.warning(parent, "Presets", text)


def open_folder(path: Path) -> bool:
    """Show `path` in the desktop's file manager."""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


@dataclass(frozen=True)
class _FactoryPreset:
    name: str
    values: Mapping[str, Any]


class PresetRow(QWidget):
    """The combo and the Presets menu button, for one operation.

    `current_values()` returns the dialog's values, and `apply_values(values)`
    hands a chosen preset's values to the dialog. `root` is the presets
    directory, `preset_store.preset_root()` when None. `label`, when given,
    is a leading caption whose buddy is the combo, for a dialog that places
    the row outside its form's label column. `document` lets factory matching
    disregard an option that cannot apply on this kind of document.
    """

    def __init__(
        self, operation, current_values, apply_values, parent=None, root=None,
        *, label=None, document=None,
    ) -> None:
        super().__init__(parent)
        self._operation = operation
        self._current_values = current_values
        self._apply_values = apply_values
        self._document = document
        self._root = Path(root) if root is not None else preset_store.preset_root()
        self._factories = {
            f"factory:{key}": _FactoryPreset(name, MappingProxyType(dict(values)))
            for key, name, values in getattr(operation, "factory_presets", ())
        }
        self.presets: list[preset_store.Preset] = []
        #: Keep the explicitly chosen ID while it matches, regardless of names.
        self._chosen_key = CUSTOM_KEY
        self._entries: dict[str, preset_store.Preset | _FactoryPreset] = {}
        self.failures: list[preset_store.PresetLoadFailure] = []

        self.combo = OptionComboBox(self)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(COMBO_CHARACTERS)
        self.combo.setIconSize(SWATCH_SIZE)
        self.combo.setToolTip(
            "Choose a user or factory preset to apply its values."
            if self._factories
            else "Choose a saved preset to apply its values."
        )
        self.combo.activated.connect(self._chosen)

        self.menu = QMenu(self)
        self.save_action = self.menu.addAction("Save Current As...", self.save_current)
        self.delete_action = self.menu.addAction("Delete Preset...", self.delete_current)
        self.import_action = None
        if preset_store.owner(operation.name) in PRESET_IMPORTERS:
            self.import_action = self.menu.addAction("Import Presets...", self.import_files)
        self.menu.addSeparator()
        self.folder_action = self.menu.addAction("Open Preset Folder", self.open_folder)

        self.button = QToolButton(self)
        self.button.setText("Presets")
        self.button.setToolTip(
            "Save, delete or import presets, or open the preset folder."
            if self.import_action is not None
            else "Save or delete presets, or open the preset folder."
        )
        self.button.setPopupMode(QToolButton.InstantPopup)
        self.button.setMenu(self.menu)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        #: The leading caption, or None when the caller labels the row itself.
        self.label = None
        if label is not None:
            self.label = QLabel(label, self)
            self.label.setBuddy(self.combo)
            layout.addWidget(self.label)
        layout.addWidget(self.combo, 1)
        layout.addWidget(self.button)
        self.reload()

    # ------------------------------------------------------------------
    # The list
    # ------------------------------------------------------------------

    def reload(self) -> None:
        """Read user presets again and show the entry the dialog matches."""
        try:
            self.presets, self.failures = preset_store.load_all(
                self._root, self._operation.name
            )
        except OSError as error:
            self.presets, self.failures = [], []
            show_error(self, f"Could not read the preset folder: {error}")
        self._entries = {**self._factories, **{f"preset:{p.stem}": p for p in self.presets}}
        blocked = self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem(CUSTOM, CUSTOM_KEY)
        for key, preset in self._entries.items():
            factory = isinstance(preset, _FactoryPreset)
            text = preset.name + FACTORY_SUFFIX if factory else preset.name
            self.combo.addItem(text, key)
            index = self.combo.count() - 1
            tip = f"{text}. Use Save Current As to make an editable copy." if factory else text
            self.combo.setItemData(index, tip, Qt.ToolTipRole)
            swatch = self._operation.preset_swatch(dict(preset.values))
            if swatch is not None:
                self.combo.setItemIcon(index, swatch_icon(swatch))
        for failure in self.failures:
            key = f"failed:{failure.name}"
            self.combo.addItem(FAILED_PREFIX + failure.name, key)
            self.combo.disable_choice(key, failure.reason)
        self.combo.blockSignals(blocked)
        self.sync(self._current_values())

    def sync(self, values: dict) -> None:
        """Show the matching entry or Custom, without applying anything."""
        key = self._chosen_key
        chosen = self._entries.get(key)
        if chosen is None or not self._holds(chosen, values):
            self._chosen_key = CUSTOM_KEY
            user = preset_store.matching(self.presets, values, self._operation)
            if user is not None:
                key = f"preset:{user.stem}"
            else:
                key = next(
                    (key for key, look in self._factories.items() if self._holds(look, values)),
                    CUSTOM_KEY,
                )
        blocked = self.combo.blockSignals(True)
        self.combo.setCurrentIndex(max(self.combo.findData(key), 0))
        self.combo.blockSignals(blocked)
        self._update_delete_action()

    def _holds(self, preset: preset_store.Preset | _FactoryPreset, values: dict) -> bool:
        held = preset.values
        if isinstance(preset, _FactoryPreset) and self._document is not None:
            state = self._operation.option_state_at
            held = {
                name: value for name, value in held.items()
                if not state(name, values).enabled or state(name, values, self._document).enabled
            }
        return preset_store.holds_values(held, values, self._operation)

    def current(self) -> preset_store.Preset | _FactoryPreset | None:
        """The preset the combo shows, or None on Custom or a failed file."""
        return self._entries.get(self.combo.currentData())

    def _update_delete_action(self) -> None:
        self.delete_action.setEnabled(isinstance(self.current(), preset_store.Preset))

    def _chosen(self, _index: int) -> None:
        preset = self.current()
        self._chosen_key = CUSTOM_KEY if preset is None else self.combo.currentData()
        self._update_delete_action()
        if preset is not None:
            self._apply_values(dict(preset.values))

    # ------------------------------------------------------------------
    # The menu
    # ------------------------------------------------------------------

    def _values_to_save(self) -> dict:
        built = {option.name for option in self._operation.options_schema() if option.is_built}
        return {name: value for name, value in self._current_values().items() if name in built}

    def save_current(self) -> bool:
        """Ask for a name and save the dialog's values under it."""
        name = ask_preset_name(self)
        if name is None:
            return False
        name = name.strip()
        if not name or name.casefold() == CUSTOM.casefold():
            show_error(self, f'A preset needs a name, and "{CUSTOM}" is taken by the list.')
            return False
        existing = preset_store.find(self.presets, name)
        if existing is not None and not confirm_replace(self, existing.name):
            return False
        try:
            saved = preset_store.save(
                name, self._operation.name, self._values_to_save(), self._root
            )
        except OSError as error:
            show_error(self, f'Could not save the preset "{name}": {error}')
            self.reload()
            return False
        # A partial preset chosen earlier still matches; the new one is the answer.
        self._chosen_key = f"preset:{saved.stem}"
        self.reload()
        return True

    def delete_current(self) -> bool:
        """Delete the user preset the combo shows, after asking."""
        preset = self.current()
        if not isinstance(preset, preset_store.Preset) or not confirm_delete(self, preset.name):
            return False
        try:
            preset_store.delete(preset)
        except OSError as error:
            show_error(self, f'Could not delete the preset "{preset.name}": {error}')
            self.reload()
            return False
        self.reload()
        return True

    def _read_import(self, paths, importers) -> tuple[list, list]:
        """Every preset `paths` hold as `(name, values)`, and `(name, reason)`
        for each file or part of one refused, by the preset's own name since
        one file can give several."""
        read: list[tuple[str, dict]] = []
        failures: list[tuple[str, str]] = []
        seen: set[str] = set()
        for path in paths:
            file_name = Path(path).name
            importer = importers.get(Path(path).suffix.casefold())
            if importer is None:
                failures.append((file_name, "is not a format this imports"))
                continue
            try:
                presets, refused = importer[1](path)
            except (OSError, ValueError) as error:
                failures.append((file_name, str(error)))
                continue
            failures.extend(refused)
            for name, values in presets:
                label = file_name if len(presets) == 1 else name
                if name.casefold() == CUSTOM.casefold():
                    failures.append((label, f'"{CUSTOM}" is the list\'s own entry'))
                elif name.casefold() in seen:
                    failures.append((label, "has the same name as another chosen preset"))
                else:
                    read.append((name, values))
                    seen.add(name.casefold())
        return read, failures

    def import_files(self) -> int:
        """Ask for foreign preset files and import each preset they hold.
        Returns how many were saved."""
        importers = PRESET_IMPORTERS[preset_store.owner(self._operation.name)]
        paths = choose_import_files(self, import_filter(importers))
        if not paths:
            return 0
        read, failures = self._read_import(paths, importers)
        taken = [name for name, _values in read if preset_store.find(self.presets, name)]
        if taken:
            answer = ask_import_conflict(self, taken)
            if answer == CANCEL:
                return 0
            if answer == SKIP:
                folded = {name.casefold() for name in taken}
                read = [(n, v) for n, v in read if n.casefold() not in folded]
        imported = 0
        known = list(self.presets)
        for name, values in read:
            try:
                known.append(
                    preset_store.save(name, self._operation.name, values, self._root, known=known)
                )
                imported += 1
            except (OSError, preset_store.PresetError) as error:
                failures.append((name, str(error)))
        self.reload()
        show_import_summary(self, imported, failures)
        return imported

    def open_folder(self) -> bool:
        """Create this operation's preset folder if need be, then show it."""
        try:
            path = preset_store.ensure_folder(self._root, self._operation.name)
        except OSError as error:
            show_error(self, f"Could not create the preset folder: {error}")
            return False
        return open_folder(path)



__all__ = [
    "CUSTOM",
    "PRESET_IMPORTERS",
    "PresetRow",
    "ask_import_conflict",
    "ask_preset_name",
    "choose_import_files",
    "confirm_delete",
    "confirm_replace",
    "import_filter",
    "open_folder",
    "show_error",
    "show_import_summary",
    "swatch_icon",
]
