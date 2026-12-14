"""Dither's form and palette picker. Only the chosen RGB bytes leave here.

The file picker supplies a draft's palette once. Variant labels and the other
blocks stay in the dialog, so reopening from remembered values or a preset
does not require the source file. Former Palette is different: the operation
resolves it on the receiving image, not on the image that recorded a step.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core import preview as previews
from daubed.core.options import ColourOption
from daubed.io import palette_io
from daubed.ops.over_layers import layers_refusal
from daubed.ui.brush_host import BrushHost
from daubed.ui.dialog_help import install_help_button, option_tooltip, plain_title
from daubed.ui.option_fields import (
    OptionColourButton,
    ValueResetButton,
    align_unit_labels,
    field_for_option,
    format_value,
    has_value_reset,
    option_row,
)
from daubed.ui.preset_row import PresetRow


class _OpaqueColourButton(OptionColourButton):
    """Reuse the swatch without offering an alpha value the effect ignores."""

    def _choose(self) -> None:
        chosen = QColorDialog.getColor(QColor(*self._value), self.window(), "Colour")
        if chosen.isValid():
            self.show_value(chosen.getRgb())
            self.colour_changed.emit(self._value)

    def show_value(self, value) -> None:
        super().show_value((*value[:3], 255))

    def _restyle(self) -> None:
        if self.isEnabled():
            super()._restyle()
        else:
            # A stylesheet fill bypasses Qt's disabled palette.
            self.setStyleSheet("")
        self.setText(f"#{self._value[0]:02X}{self._value[1]:02X}{self._value[2]:02X}")


class DitherDialog(BrushHost, QDialog):
    def __init__(
        self, operation, document=None, parent=None, *, preview=None, layers=None,
        primary=None, secondary=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self._operation = operation
        self._document = document
        self._preview = preview
        self._layers = None if layers is None else tuple(layers)
        self._drawing_colours = (
            None if primary is None or secondary is None
            else ((*primary[:3], 255), (*secondary[:3], 255))
        )
        self._defaults = {option.name: option.default for option in operation.options_schema()}
        self._values = operation.options
        self._file_palettes = ()
        # Forgive only a remembered target at open. Later choices, including a
        # preset explicitly asking for the same invalid target, stay selected.
        if self._values["target"] == "former" and document is not None:
            from daubed.ops.dither import palette_colours

            if not palette_colours(document.former_palette):
                self._values["target"] = self._defaults["target"]
        elif self._values["target"] == "loaded" and not self._values["palette"]:
            self._values["target"] = self._defaults["target"]

        self.preset_row = PresetRow(
            operation, self.values, self._apply_preset, self, label="Preset"
        )
        form = QFormLayout()
        form.addRow(self.preset_row)
        self._rows = {}
        self._fields = {}
        self.reset_buttons = {}
        units = []
        for option in operation.options_schema():
            name = option.name
            if name == "palette":
                field = self._make_palette_field()
                row = field
            else:
                value = self._values[name]
                changed = lambda value, name=name: self._set_value(name, value)  # noqa: E731
                if isinstance(option, ColourOption):
                    field = _OpaqueColourButton()
                    field.setAutoDefault(False)
                    field.show_value(value)
                    field.colour_changed.connect(changed)
                else:
                    field = field_for_option(
                        option, value, changed, allow_slider=True, unit_beside=True
                    )
                button = None
                if has_value_reset(option):
                    button = ValueResetButton(lambda name=name: self._reset_value(name))
                    button.describe(
                        f"Reset {option.label} to default ({format_value(option, option.default)})"
                    )
                    self.reset_buttons[name] = button
                row = option_row(field, option, button)
                unit = getattr(row, "unit_label", None) or getattr(field, "unit_label", None)
                if unit is not None:
                    units.append(unit)
                self._fields[name] = field
            row.setToolTip(option_tooltip(option.tip))
            field.setToolTip(option_tooltip(option.tip))
            form.addRow(option.label, row)
            label = form.labelForField(row)
            label.setBuddy(self.browse_button if name == "palette" else field)
            self._rows[name] = (label, row)
            if name == "colour_b":
                self.use_drawing_button = QPushButton("Use Drawing Colours")
                self.use_drawing_button.setAutoDefault(False)
                self.use_drawing_button.setToolTip(
                    "Copy primary and secondary RGB, ignoring their alpha."
                )
                self.use_drawing_button.clicked.connect(self._use_drawing_colours)
                form.addRow("", self.use_drawing_button)
        align_unit_labels(units)

        self._refusal = QLabel()
        self._refusal.setTextFormat(Qt.PlainText)
        self._refusal.setWordWrap(True)
        self.preview_box = QCheckBox("Preview")
        self._expensive_preview = False
        self.preview_box.setVisible(document is not None)
        self.preview_box.setChecked(operation.preview_default)
        self.preview_box.toggled.connect(self._push_preview)
        self._buttons = self._make_buttons()
        title = plain_title(operation.title, operation.name)
        self.help_button = install_help_button(
            self, self._buttons, operation.help_entries, title=title,
            summary=operation.status_tip, page=operation.help_page, find=title,
        )
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self._refusal)
        layout.addWidget(self.preview_box)
        layout.addWidget(self._buttons)
        self._refresh()

    def _make_buttons(self) -> QDialogButtonBox:
        """OK, Cancel and Restore Defaults, wired."""
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)
        return buttons

    def _set_ok_enabled(self, enabled: bool) -> None:
        ok = self._buttons.button(QDialogButtonBox.Ok)
        if ok is not None:
            ok.setEnabled(enabled)

    def _make_palette_field(self) -> QWidget:
        field = QWidget()
        layout = QHBoxLayout(field)
        layout.setContentsMargins(0, 0, 0, 0)
        self.browse_button = QPushButton("Browse...")
        self.browse_button.setAutoDefault(False)
        self.browse_button.clicked.connect(self._browse)
        self.block_combo = QComboBox()
        self.block_combo.setAccessibleName("Palette block")
        self.block_combo.currentIndexChanged.connect(self._choose_block)
        self._palette_count = QLabel()
        layout.addWidget(self.browse_button)
        layout.addWidget(self.block_combo)
        layout.addWidget(self._palette_count, 1)
        return field

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Palette for Dither", "", palette_io.palette_filter_string(),
        )
        if not path:
            return
        try:
            chosen = palette_io.read_palettes(path, pad_paintnet=False)
        except (palette_io.PaletteReadError, OSError) as exc:
            QMessageBox.critical(self, "Could not read palette", f"{Path(path).name}\n\n{exc}")
            return
        self._file_palettes = chosen.palettes
        with QSignalBlocker(self.block_combo):
            self.block_combo.clear()
            self.block_combo.addItems(chosen.block_labels)
        self._choose_block(0)

    def _choose_block(self, index: int) -> None:
        if 0 <= index < len(self._file_palettes):
            from daubed.ops.dither import palette_colours

            self._set_value("palette", palette_colours(self._file_palettes[index]))

    def _use_drawing_colours(self) -> None:
        # The Effect Brush's window may have stayed open while they changed.
        self._refresh_inputs()
        if self._drawing_colours is not None:
            self._show_values(dict(zip(("colour_a", "colour_b"), self._drawing_colours)))

    def _set_value(self, name: str, value) -> None:
        self._values[name] = value
        self._refresh()

    def _show_values(self, values) -> None:
        self._values.update(values)
        for name, value in values.items():
            if name in self._fields:
                self._fields[name].show_value(value)
        self._refresh()

    def _reset_value(self, name: str) -> None:
        self._show_values({name: self._defaults[name]})

    def _restore_defaults(self) -> None:
        self._apply_preset(self._defaults)

    def _apply_preset(self, values) -> None:
        if "palette" in values:
            self._file_palettes = ()
            with QSignalBlocker(self.block_combo):
                self.block_combo.clear()
        self._show_values(values)

    def _refresh(self) -> None:
        target = self._values["target"]
        two = target == "two"
        halftone = self._values["method"] in ("dots", "lines")
        for name, enabled in (
            ("levels", target in ("rgb", "luma")),
            ("colour_a", two), ("colour_b", two),
            ("palette", target == "loaded"),
            ("period", halftone), ("angle", halftone),
        ):
            for widget in self._rows[name]:
                widget.setEnabled(enabled)
        self.use_drawing_button.setEnabled(two and self._drawing_colours is not None)
        self.block_combo.setVisible(len(self._file_palettes) > 1)
        count = len(self._values["palette"])
        self._palette_count.setText(f"{count} {'colour' if count == 1 else 'colours'}")
        reason = self._run_refusal()
        self._refusal.setText(reason)
        self._refusal.setVisible(bool(reason))
        self._set_ok_enabled(not reason)
        self.preset_row.sync(self._values)
        self._check_preview_opt_in()
        self._values_changed()
        self._push_preview()

    def _check_preview_opt_in(self) -> None:
        """Untick Preview, once, when a full error diffusion preview would be
        slow, so the user turns it on themselves. Pushes nothing."""
        expensive = self._operation.preview_needs_opt_in(self._document, self._values)
        if expensive and not self._expensive_preview:
            with QSignalBlocker(self.preview_box):
                self.preview_box.setChecked(False)
        self._expensive_preview = expensive
        self.preview_box.setToolTip(
            "Large error diffusion scans the full selection or layer. Turn Preview on to run it."
            if expensive else ""
        )

    def _run_refusal(self) -> str:
        if self._values["target"] == "loaded" and not self._values["palette"]:
            if self._file_palettes:
                return "This palette block has no usable colours: all entries are transparent."
            if self._document is None:
                return "Browse for a palette with at least one usable colour."
        if self._document is None:
            return ""  # A macro can be edited with no receiving image yet.
        if self._layers:
            return layers_refusal(self._operation, self._document, self._layers, self._values)
        verdict = self._operation.can_run(self._document, self._values)
        return "" if verdict.enabled else verdict.reason

    def _push_preview(self) -> None:
        if self._preview is not None:
            spec = None
            if self.preview_box.isChecked() and not self._refusal.text():
                spec = previews.preview_for(
                    self._operation, self.values(), self._document, layers=self._layers,
                )
            self._preview(spec)

    def accept(self) -> None:
        if not self._run_refusal():
            super().accept()

    # ------------------------------------------------------------------
    # The Effect Brush's settings window (`ui/brush_host.py`)
    # ------------------------------------------------------------------

    #: A remembered target that no longer applies is replaced at open, and
    #: the brush must paint what the form shows.
    stores_opening_draft = True

    def _draft_refusal(self) -> str:
        """Shown in this dialog's own label."""
        return self._run_refusal()

    def _renew_counts(self) -> None:
        """A deselect or a stroke can make the preview the slow kind with the
        window open: ask again, before the next preview is pushed."""
        self._check_preview_opt_in()

    def _land_values(self, values: dict) -> None:
        """Keep the loaded file's blocks when the palette landing is the one
        already showing (Revert after a block pick, say)."""
        same = lambda colours: tuple(map(tuple, colours))  # noqa: E731
        if "palette" in values and same(values["palette"]) == same(self._values["palette"]):
            values = {name: value for name, value in values.items() if name != "palette"}
        self._apply_preset(values)

    def take_inputs(self, extra: dict) -> None:
        """Take the drawing colours as they are now. Never `_refresh`, which
        ends in a preview build, and error diffusion is the slow one."""
        primary, secondary = extra.get("primary"), extra.get("secondary")
        self._drawing_colours = (
            None if primary is None or secondary is None
            else ((*primary[:3], 255), (*secondary[:3], 255))
        )
        self.use_drawing_button.setEnabled(
            self._values["target"] == "two" and self._drawing_colours is not None
        )

    def view_state(self):
        """The loaded file's blocks and the one chosen: the file is read once."""
        if not self._file_palettes:
            return None
        labels = tuple(self.block_combo.itemText(i) for i in range(self.block_combo.count()))
        return self._file_palettes, labels, self.block_combo.currentIndex()

    def restore_view_state(self, state) -> None:
        if not state:
            return
        palettes, labels, index = state
        self._file_palettes = palettes
        with QSignalBlocker(self.block_combo):
            self.block_combo.clear()
            self.block_combo.addItems(labels)
            self.block_combo.setCurrentIndex(index)
        self._refresh()

    def values(self) -> dict:
        return dict(self._values)
