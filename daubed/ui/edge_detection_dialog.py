"""Generated Edge Detection form with a primary swatch and palette bounds."""

from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import QPushButton

from daubed.ui.operation_dialog import OperationDialog


class EdgeDetectionDialog(OperationDialog):
    def __init__(
        self, operation, document=None, parent=None, *, preview=None, layers=None,
        primary=None,
    ) -> None:
        super().__init__(operation, document, parent, preview=preview, layers=layers)
        palette = None if document is None else document.palette
        self._primary_field = "ink_colour" if palette is None else "edge_index"
        self._primary = primary
        if palette is not None:
            _, field = self._resettable["edge_index"]
            with QSignalBlocker(field):
                field.setMaximum(len(palette) - 1)

        self.use_primary_button = QPushButton("Use Primary", self)
        self.use_primary_button.setAutoDefault(False)
        self.use_primary_button.setEnabled(document is not None and primary is not None)
        tip = (
            "Copy the primary colour to Ink colour." if palette is None
            else "Copy the primary palette index to Edge index."
        )
        self.use_primary_button.setToolTip(tip)
        self.use_primary_button.clicked.connect(self._use_primary)
        self.layout().itemAt(0).layout().addRow("", self.use_primary_button)

    def take_inputs(self, extra: dict) -> None:
        """Take the primary as it is now, for the Effect Brush's window."""
        self._primary = extra.get("primary")
        self.use_primary_button.setEnabled(self._document is not None and self._primary is not None)

    def _use_primary(self) -> None:
        # The Effect Brush's window may have stayed open while it changed.
        self._refresh_inputs()
        if self._primary is None:
            return
        name = self._primary_field
        option, field = self._resettable[name]
        draft = {**self._values, name: option.clamp(self._primary)}
        value = self._shown(name, draft)
        field.show_value(value)
        if value != self._values[name]:
            self._set_value(name, value)
