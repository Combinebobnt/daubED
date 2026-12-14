"""Apply Colormap's generated form, plus the file, table and readouts it needs.

**What OK applies.** A computed source is rebuilt from the image's palette at
apply time, so only its row and fade are stored. A loaded source applies the
`remap` option, the 256 indices of one row. While a colormap file is loaded
here and Loaded table is the source, `remap` *follows* the table and row on
show: choosing either, loading a file, or switching to Loaded rewrites it. A
preset, a macro or Recolour Wizard step, or stored values bring a remap of
their own, which is *held* as it is until one of those choices replaces it;
with no file loaded it reads "Held row N (no file loaded)".

**Loading follows Color Lookup's snapshot rule.** A file is read once per
explicit Load or Recent choice, then held, so a file changing on disk while
the dialog is open changes nothing. A failed load clears the held table, so
OK can never apply an earlier row while the dialog names a file that failed.

**Seeding.** Opened from the menu, the window hands over the Palette Preview
dock's Light controls (`colormap_seed`), which beat the stored values, so the
dialog opens on the row being looked at. Editing a macro or wizard step
passes no seed and shows the step's own values.

**Light.** The canvas draws every indexed preview through the dock's remap,
so with the dock's Light on, the preview would be lit twice. The dialog turns
`light` off while it is open and puts it back on Cancel; on OK it stays off
when `bakes` (the pixels now carry the light), else it is put back too. As
the Effect Brush's settings window it holds Light off until it closes, and a
window rebuilt for the same effect is handed the hold (`modes`) rather than
taking its own (`palette_preview_dock.ModesHeldOff`).

**As the Effect Brush's window** (`ui/brush_host.py`) a stored draft
remembers its file as OK does, the loaded file and table survive a rebuild,
and values stored elsewhere land as held, so the window never re-derives a
`remap` from its own file and stores it over the one that moved.
"""

from __future__ import annotations

import os

from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QToolButton,
    QWidget,
)

from daubed.core.options import ColourOption, RemapOption
from daubed.core.palette_view import COMPUTED_ROWS
from daubed.io.colormap_io import ColormapReadError, file_filter, read_colormaps, row_labels
from daubed.ops.apply_colormap import GUARD, count_landings, guarded, landing_text
from daubed.ops.over_layers import layers_refusal
from daubed.ui.dialog_help import option_tooltip
from daubed.ui.dialog_layout import plain_label
from daubed.ui.dither_dialog import _OpaqueColourButton
from daubed.ui.operation_dialog import OperationDialog, preview_checkbox
from daubed.ui.palette_preview_dock import ModesHeldOff, playpal_mismatch

NO_FILE = "No colormap file loaded."
NO_TABLE = "Load a colormap file to choose a table row."
LIGHT_NOTE = "Palette Preview's Light is off while this window is open."
LIGHT_BAKES_NOTE = (
    "Palette Preview's Light is off while this window is open, and stays off "
    "after OK, since the pixels then carry the light."
)
ROW_NEEDS_FILE = "Load a colormap file to choose another row; the held row applies as it is."
TABLE_NEEDS_LOADED = "Choose Loaded table as the source to pick a table."
IDENTITY = tuple(range(256))


def _menu_text(path: str) -> str:
    """`COLORMAP.lmp (folder)`, ampersands doubled so none becomes a mnemonic."""
    folder = os.path.basename(os.path.dirname(path)) or os.path.dirname(path)
    return f"{os.path.basename(path)} ({folder})".replace("&", "&&")


class _HeldRow(QLabel):
    """The `remap` option's row: a readout, since 256 indices are not edited
    by hand. The dialog writes its text; `show_value` is the field contract."""

    def show_value(self, _value) -> None:
        pass


class ApplyColormapDialog(OperationDialog):
    def __init__(
        self, operation, document=None, parent=None, *, preview=None, layers=None,
        colormap_seed=None, recent=(), remember=None, light=None, bakes=False, dock=None,
        modes=None,
    ) -> None:
        self._ready = False
        self._set = None
        self._path: str | None = None
        self._table = 0
        self._follows = False
        stored = operation.options
        #: The row a held `remap` arrived with, or None when none is held: a
        #: remap stored beside a computed source is a leftover, not a table.
        self._held_row = stored["row"] if stored["source"] == "loaded" else None
        self._landings: dict = {}
        layers = None if layers is None else tuple(layers)
        super().__init__(operation, document, parent, preview=preview, layers=layers)
        self._remember = remember

        form = self.layout().itemAt(0).layout()
        source_row, _ = form.getWidgetPosition(self._rows["source"])

        self.load_button = QPushButton("&Load...", self)
        self.load_button.setAutoDefault(False)
        self.load_button.setToolTip(
            "Read COLORMAP, FOGMAP or Boom colormaps from a WAD, a pk3 or a raw lump."
        )
        self.load_button.clicked.connect(self._browse)
        # A menu, not a combo box: a Recent load must be an explicit choice.
        self.recent = QToolButton(self)
        self.recent.setText("&Recent")
        self.recent.setPopupMode(QToolButton.InstantPopup)
        self.recent_menu = QMenu(self.recent)
        self.recent_menu.setToolTipsVisible(True)
        self.recent.setMenu(self.recent_menu)
        self._fill_recent(recent)
        self.file_name = plain_label(self, NO_FILE)
        files = QWidget(self)
        file_row = QHBoxLayout(files)
        file_row.setContentsMargins(0, 0, 0, 0)
        file_row.addWidget(self.load_button)
        file_row.addWidget(self.recent)
        file_row.addWidget(self.file_name, 1)
        form.insertRow(source_row + 1, "File", files)
        self.load_error = plain_label(self)
        self.load_error.hide()
        form.insertRow(source_row + 2, self.load_error)

        self.table_combo = QComboBox(self)
        self.table_combo.setAccessibleName("Table")
        self.table_combo.currentIndexChanged.connect(self._choose_table)
        form.insertRow(source_row + 3, "&Table", self.table_combo)

        row_at, _ = form.getWidgetPosition(self._rows["row"])
        self.row_label = plain_label(self)
        form.insertRow(row_at + 1, "", self.row_label)

        layout = self.layout()
        self.landings = plain_label(self)
        self.mismatch = plain_label(self)
        self.light_note = plain_label(self, LIGHT_BAKES_NOTE if bakes else LIGHT_NOTE)
        self.refusal = plain_label(self)
        for label in (self.landings, self.mismatch, self.light_note, self.refusal):
            layout.insertWidget(layout.count() - 1, label)

        self._seed(colormap_seed)
        self._modes = modes if modes is not None else ModesHeldOff(
            (light,), bakes=bakes, dock=dock,
        )
        self.light_note.setVisible(self._modes.holding)
        self._ready = True
        self._settle()

    # Seeding and loading

    def _seed(self, seed) -> None:
        """Start on the dock's Light controls, `LightState`, when given."""
        if seed is None:
            return
        values = {"row": int(seed.row), "fade": (*seed.fade, 255)}
        if seed.colormaps is not None:
            self._hold_set(seed.colormaps, seed.path, seed.table or 0)
        if seed.colormaps is not None and seed.table is not None:
            values["source"] = "loaded"
            self._follows = True
        else:
            values["source"] = "computed"
        self._values.update(values)
        for name in values:
            self._resettable[name][1].show_value(self._shown(name, self._values))

    def _fill_recent(self, paths) -> None:
        self._recent_paths = list(paths)
        self.recent_menu.clear()
        for path in self._recent_paths:
            action = self.recent_menu.addAction(_menu_text(path))
            action.setToolTip(path)
            action.setData(path)
            action.triggered.connect(lambda _checked=False, p=path: self.load_path(p))
        self.recent.setEnabled(bool(self._recent_paths))

    def _hold_set(self, found, path, table: int) -> None:
        self._set = found
        self._path = path
        self._table = table
        blocked = self.table_combo.blockSignals(True)
        self.table_combo.clear()
        if found is not None:
            for label in found.labels:
                self.table_combo.addItem(label)
            self.table_combo.setCurrentIndex(table)
        self.table_combo.blockSignals(blocked)
        shown = path or (found.source if found is not None else "")
        self.file_name.setText(os.path.basename(shown) if found is not None else NO_FILE)
        self.file_name.setToolTip(shown)

    def load_path(self, path: str) -> None:
        """Read `path` as an explicit choice. Public so a test can drive it
        without a native file chooser."""
        try:
            found = read_colormaps(path)
        except (ColormapReadError, OSError) as error:
            # A failed reload must not leave an earlier row ready to apply.
            self._hold_set(None, None, 0)
            self._follows = False
            self._held_row = None
            self._values["remap"] = IDENTITY
            self.file_name.setText(os.path.basename(path))
            self.file_name.setToolTip(path)
            self.load_error.setText(f"Could not load this file. {error}")
            self.load_error.show()
            self._settle()
            return
        self.load_error.hide()
        self._hold_set(found, os.path.abspath(path), 0)
        self._choose_loaded()

    def _browse(self) -> None:
        start = os.path.dirname(self._path) if self._path else ""
        if not start and self._recent_paths:
            start = os.path.dirname(self._recent_paths[0])
        path, _filter = QFileDialog.getOpenFileName(self, "Load Colormap", start, file_filter())
        if path:
            self.load_path(path)

    def _choose_table(self, index: int) -> None:
        if self._set is None or index < 0:
            return
        self._table = index
        self._choose_loaded()

    def _choose_loaded(self) -> None:
        self._follows = True
        if self._values["source"] != "loaded":
            self._values["source"] = "loaded"
            self._resettable["source"][1].show_value("loaded")
        self._settle()

    # The base's edit paths, told which edits replace a held table

    def _set_value(self, name: str, value) -> None:
        if self._set is not None and (name == "row" or (name == "source" and value == "loaded")):
            self._follows = True
        super()._set_value(name, value)

    def _reset_value(self, name: str) -> None:
        if name == "row" and self._set is not None:
            self._follows = True
        super()._reset_value(name)

    def _apply_preset(self, values: dict) -> None:
        if "remap" in values:
            self._follows = False
            source = values.get("source", self._values["source"])
            self._held_row = values.get("row", self._values["row"]) if source == "loaded" else None
        super()._apply_preset(values)

    def _make_preview_box(self):
        if self._document is None:
            return None
        return preview_checkbox(
            self._operation, self._values, self._document, self._push_preview, always=True,
        )

    def _make_field(self, option, state):
        if isinstance(option, RemapOption):
            field = _HeldRow(self)
            field.setAccessibleName(option.label)
            return field
        if isinstance(option, ColourOption):
            field = _OpaqueColourButton()
            field.setAutoDefault(False)
            field.setAccessibleName(f"{option.label} RGB")
            field.show_value(state.value)
            field.colour_changed.connect(lambda value: self._set_value(option.name, value))
            return field
        return super()._make_field(option, state)

    # Refresh

    def _settle(self) -> None:
        if not self._ready:
            return
        if self._values["source"] == "loaded" and not self._follows and self._held_row is not None:
            # A held row is display only: it names the remap, never chooses it.
            self._values["row"] = self._held_row
        self._narrow_row()
        if self._follows and self._set is not None and self._values["source"] == "loaded":
            rows = self._set.tables[self._table].rows
            self._values["remap"] = tuple(int(i) for i in rows[self._values["row"]])
        super()._settle()
        self._refresh_readouts()

    def _narrow_row(self) -> None:
        """The row field spans the table on show. A computed row past 31 is
        kept, so its refusal shows rather than the value silently moving."""
        field = self._resettable["row"][1]
        row = self._values["row"]
        loaded = self._values["source"] == "loaded"
        if loaded and self._set is not None:
            last = len(self._set.tables[self._table].rows) - 1
            if row > last:
                row = self._values["row"] = last
        elif loaded:
            last = 255
        else:
            last = max(COMPUTED_ROWS - 1, row)
        for part in (field.spin, field.slider):
            blocked = part.blockSignals(True)
            part.setRange(0, last)
            part.blockSignals(blocked)
        field.show_value(row)

    def _refresh_readouts(self) -> None:
        values = self._values
        loaded = values["source"] == "loaded"
        row = values["row"]
        row_field = self._resettable["row"][1]
        row_held = loaded and self._set is None
        if row_held:
            row_field.setEnabled(False)
            self._labels["row"].setEnabled(False)
        tip = ROW_NEEDS_FILE if row_held else self._resettable["row"][0].tip
        row_field.setToolTip(option_tooltip(tip))
        row_field.setStatusTip(tip)
        self.table_combo.setEnabled(loaded and self._set is not None)
        self.table_combo.setToolTip("" if loaded else TABLE_NEEDS_LOADED)

        if loaded and self._set is not None:
            labels = self._set.tables[self._table].row_labels
        else:
            labels = row_labels(COMPUTED_ROWS if not loaded else 256)
        self.row_label.setText(labels[row] if row < len(labels) else str(row))

        held = self._resettable["remap"][1]
        if not loaded:
            held.setText("")
        elif self._follows and self._set is not None:
            table = self._set.tables[self._table]
            held.setText(f"{table.name} row {row}, from {self._set.source}")
        elif self._nothing_held():
            held.setText(NO_FILE)
        else:
            held.setText(f"Held row {row}" + ("" if self._set is not None else " (no file loaded)"))

        mismatch = playpal_mismatch(self._set, self._document) if loaded else ""
        self.mismatch.setText(mismatch)
        self.mismatch.setVisible(bool(mismatch))

        reason = self._run_refusal()
        self.refusal.setText(reason)
        self.refusal.setVisible(bool(reason))
        self._set_ok_enabled(not reason)
        count = "" if reason else self._landing_count_text()
        self.landings.setText(count)
        self.landings.setVisible(bool(count))

    def _landing_count_text(self) -> str:
        if self._document is None:
            return ""
        try:
            table = guarded(self._document, self._values)
        except (ValueError, TypeError, OverflowError):
            return ""
        # Counted once per table: a modal dialog's image cannot move, and the
        # Effect Brush's window starts afresh when it has (`_renew_counts`).
        count = self._landings.get(table.landed)
        if count is None:
            count = self._landings[table.landed] = count_landings(
                self._document, table, self._layers,
            )
        return landing_text(count, GUARD.clamp(self._values["onto_transparent"]), done=False)

    def _nothing_held(self) -> bool:
        return (
            self._values["source"] == "loaded" and self._set is None
            and (self._held_row is None or self._values["remap"] == IDENTITY)
        )

    def _run_refusal(self) -> str:
        if self._nothing_held():
            return NO_TABLE
        if self._document is None:
            return ""
        if self._layers:
            return layers_refusal(self._operation, self._document, self._layers, self._values)
        verdict = self._operation.can_run(self._document, self._values)
        return "" if verdict.enabled else verdict.reason

    def _remember_file(self) -> None:
        """Hand the loaded file to Recent when what is kept came from it."""
        from_file = self._follows and self._values["source"] == "loaded"
        if self._remember is not None and self._path and from_file:
            self._remember(self._path)

    def accept(self) -> None:
        if self._run_refusal():
            return
        self._remember_file()
        super().accept()

    def done(self, result: int) -> None:
        self._modes.release(result == QDialog.Accepted)
        super().done(result)

    # ------------------------------------------------------------------
    # The Effect Brush's settings window (`ui/brush_host.py`)
    # ------------------------------------------------------------------

    def _draft_refusal(self) -> str:
        """Shown in this dialog's own label."""
        return self._run_refusal()

    def _draft_stored(self) -> None:
        self._remember_file()

    def _land_values(self, values: dict) -> None:
        """Values stored elsewhere (or Revert's) land as held. A resync lands
        only the keys that moved, and one carrying `row` without `remap` must
        not re-derive `remap` from this window's loaded set and store it. One
        moving none of the three (only `fade`, say) keeps following the file."""
        if values.keys() & {"row", "source", "remap"}:
            self._follows = False
            source = values.get("source", self._values["source"])
            self._held_row = values.get("row", self._values["row"]) if source == "loaded" else None
        super()._apply_preset(values)

    def _renew_counts(self) -> None:
        """Count landings again after the image moved."""
        super()._renew_counts()
        self._landings.clear()
        self._refresh_readouts()

    def take_inputs(self, extra: dict) -> None:
        """Recent as it is now."""
        recent = extra.get("recent")
        if recent is not None and list(recent) != self._recent_paths:
            self._fill_recent(recent)

    def view_state(self):
        """The loaded file: `(set, path, table, follows)`, or None."""
        if self._set is None:
            return None
        return (self._set, self._path, self._table, self._follows)

    def restore_view_state(self, state) -> None:
        """Hold the replaced window's file again. It follows only where it
        still names the stored `remap`, so restoring it stores nothing."""
        if not (isinstance(state, tuple) and len(state) == 4) or state[0] is None:
            return
        found, path, table, follows = state
        self._hold_set(found, path, table)
        rows = found.tables[table].rows
        row = self._values["row"]
        self._follows = bool(
            follows and self._values["source"] == "loaded" and row < len(rows)
            and tuple(int(i) for i in rows[row]) == tuple(self._values["remap"])
        )
        self._settle()


__all__ = [
    "IDENTITY",
    "LIGHT_BAKES_NOTE",
    "LIGHT_NOTE",
    "NO_FILE",
    "NO_TABLE",
    "ApplyColormapDialog",
]
