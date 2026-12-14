"""Channel Mixer's compact matrix and quick-channel editors.

Every cell edits one ordinary option. Changing mode or Monochrome only
changes which editors are shown; the entire draft remains available for
presets and for switching back. Only the caller commits accepted values.
"""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from daubed.core.preview import preview_for
from daubed.ui.brush_host import BrushHost
from daubed.ui.dialog_help import install_help_button, option_tooltip, plain_title
from daubed.ui.operation_dialog import preview_checkbox, previewing
from daubed.ui.option_fields import field_for_option
from daubed.ui.preset_row import PresetRow

_RGB = ("red", "green", "blue")
_PRESERVE = "preserve_luminosity"
_MONO_REASON = (
    "Unavailable in Monochrome: restoring the original luminosity would undo the Grey weights."
)


class ChannelMixerDialog(BrushHost, QDialog):
    def __init__(
        self, operation, document=None, parent=None, *, preview=None, layers=None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self._operation = operation
        self._document = document
        self._preview = preview
        self._layers = layers
        self._values = dict(operation.options)
        self._schema = {option.name: option for option in operation.options_schema()}
        self.fields: dict[str, QWidget] = {}

        self.preset_row = PresetRow(
            operation, self.values, self._apply_preset, self, label="Preset", document=document,
        )
        form = QFormLayout()
        form.addRow(self.preset_row)
        form.addRow("Mode", self._field("mode", "Mode"))

        self._mix = QWidget()
        mix_layout = QVBoxLayout(self._mix)
        mix_layout.setContentsMargins(0, 0, 0, 0)
        monochrome = self._field("monochrome", "Monochrome")
        monochrome.setText("Monochrome")
        mix_layout.addWidget(monochrome)
        mix_layout.addLayout(self._matrix())
        preserve = self._field(_PRESERVE, "Preserve luminosity")
        preserve.setText("Preserve luminosity")
        mix_layout.addWidget(preserve)

        self._quick = QWidget()
        quick_form = QFormLayout(self._quick)
        quick_form.setContentsMargins(0, 0, 0, 0)
        for name in ("source", "destination"):
            label = name.capitalize()
            quick_form.addRow(label, self._field(name, label))
        self._destination_label = quick_form.labelForField(self.fields["destination"])

        # Identity can have no preview spec, but the first edit can produce one.
        self.preview_box = None
        if document is not None:
            self.preview_box = preview_checkbox(
                operation, self._values, document, self._push_preview, always=True,
            )
        buttons = self._make_buttons()
        title = plain_title(operation.title, operation.name)
        self.help_button = install_help_button(
            self, buttons, self._help_entries, title=title, summary=operation.status_tip,
            page=operation.help_page, find=title,
        )

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self._mix)
        layout.addWidget(self._quick)
        layout.addStretch()
        if self.preview_box is not None:
            layout.addWidget(self.preview_box)
        layout.addWidget(buttons)
        self._show_mode()
        self._push_preview()

    def _make_buttons(self) -> QDialogButtonBox:
        """OK, Cancel and Restore Defaults, wired."""
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)
        return buttons

    def _field(self, name: str, label: str) -> QWidget:
        option = self._schema[name]
        field = field_for_option(
            option, self._values[name], lambda value: self._edit(name, value), unit_beside=True,
        )
        field.setObjectName(name)
        field.setAccessibleName(label)
        field.setToolTip(option_tooltip(option.tip))
        field.setStatusTip(option.tip)
        self.fields[name] = field
        return field

    def _matrix(self) -> QGridLayout:
        grid = QGridLayout()
        grid.addWidget(QLabel("Input weights"), 0, 1, 1, len(_RGB), Qt.AlignHCenter)
        grid.addWidget(QLabel("Output"), 1, 0)
        for column, channel in enumerate((*_RGB, "constant"), 1):
            grid.addWidget(QLabel(f"{channel.capitalize()} (%)"), 1, column, Qt.AlignHCenter)
        self._rows = {}
        for row, channel in enumerate((*_RGB, "grey"), 2):
            output = channel.capitalize()
            label = QLabel(output)
            grid.addWidget(label, row, 0)
            cells = []
            for column, source in enumerate((*_RGB, "constant"), 1):
                term = "constant" if source == "constant" else f"{source} input"
                field = self._field(f"{channel}_{source}", f"{output} output, {term} (%)")
                field.setAlignment(Qt.AlignRight)
                # Publish a typed percentage once, not each of its digits.
                field.setKeyboardTracking(False)
                grid.addWidget(field, row, column)
                cells.append(field)
            label.setBuddy(cells[0])
            self._rows[channel] = (label, *cells)
        return grid

    def _show_mode(self) -> None:
        mode = self._values["mode"]
        monochrome = self._values["monochrome"]
        self._mix.setVisible(mode == "mix")
        self._quick.setVisible(mode != "mix")
        two_channels = mode in ("swap", "copy")
        self.fields["destination"].setVisible(two_channels)
        self._destination_label.setVisible(two_channels)
        for channel, row in self._rows.items():
            for widget in row:
                widget.setVisible((channel == "grey") == monochrome)
        preserve = self.fields[_PRESERVE]
        preserve.setEnabled(not monochrome)
        tip = self._schema[_PRESERVE].tip
        if monochrome:
            tip = f"{tip} {_MONO_REASON}"
        preserve.setToolTip(option_tooltip(tip))
        preserve.setStatusTip(tip)

    def _help_entries(self) -> tuple:
        entries = self._operation.help_entries()
        if not (self._values["mode"] == "mix" and self._values["monochrome"]):
            return entries
        return tuple(
            entry._replace(reason=_MONO_REASON)
            if getattr(entry.option, "name", None) == _PRESERVE else entry
            for entry in entries
        )

    def _edit(self, name: str, value) -> None:
        self._values[name] = self._schema[name].clamp(value)
        if name in ("mode", "monochrome"):
            self._show_mode()
        self._changed()

    def _apply_preset(self, values: dict) -> None:
        for name, value in values.items():
            self._values[name] = self._schema[name].clamp(value)
        for name, field in self.fields.items():
            field.show_value(self._values[name])
        self._show_mode()
        self._changed()

    def _restore_defaults(self) -> None:
        self._apply_preset({name: option.default for name, option in self._schema.items()})

    def _changed(self) -> None:
        self.preset_row.sync(self._values)
        self._values_changed()
        self._push_preview()

    def _push_preview(self) -> None:
        if self._preview is not None:
            self._preview(
                preview_for(self._operation, self.values(), self._document, layers=self._layers)
                if previewing(self.preview_box) else None
            )

    def values(self) -> dict:
        """The complete draft, including options hidden by the current mode."""
        return dict(self._values)


__all__ = ["ChannelMixerDialog"]
