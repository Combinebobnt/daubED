"""Match Colours' dialog: pick a source, measure it, preview the match.

The source itself is never stored. Choosing one takes a snapshot, counts its
colour statistics and writes them into the `reference` option, which is all
the operation reads; so a preset or a macro step holding a reference applies
with no source open at all. A draft opened with a reference already held
starts on a "Stored reference" row instead of the prompt.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from daubed.core.colour_stats import moments_from_value, moments_of_rgba, value_from_moments
from daubed.core.preview import preview_for
from daubed.core.progress import Cancelled
from daubed.ops.match_colours import target_moments
from daubed.ui import progress
from daubed.ui.brush_host import BrushHost
from daubed.ui.colour_swatch import ColourSwatch
from daubed.ui.dialog_help import install_help_button, option_tooltip, plain_title
from daubed.ui.operation_dialog import preview_checkbox, previewing
from daubed.ui.option_fields import field_for_option
from daubed.ui.preset_row import PresetRow
from daubed.ui.source_combo import SourceCombo

STORED_REFERENCE = "Stored reference"
NO_VISIBLE_PIXEL = "That source has no visible pixel to measure."
LOAD_FAILED = "Could not measure that source."


def _mean_rgba(moments):
    if moments.is_empty:
        return None
    return (*(int(min(255, max(0, round(v)))) for v in moments.mean), 255)


class MatchColoursDialog(BrushHost, QDialog):
    def __init__(
        self, operation, document=None, parent=None, *, preview=None, layers=None, sources=(),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self._operation = operation
        self._document = document
        self._preview = preview
        self._layers = layers
        self._values = dict(operation.options)
        self._schema = {option.name: option for option in operation.options_schema()}
        self._defaults = {name: option.default for name, option in self._schema.items()}
        self._held = self._values["reference"]
        self.fields: dict[str, QWidget] = {}

        self.preset_row = PresetRow(
            operation, self.values, self._apply_preset, self, label="Preset", document=document,
        )
        self.source = SourceCombo(
            sources, self, held_label=STORED_REFERENCE if self._held else "",
        )
        self.source.setObjectName("source")
        self.source.setAccessibleName("Source")
        tip = self._schema["reference"].tip
        self.source.setToolTip(option_tooltip(tip))
        self.source.setStatusTip(tip)
        self.source.chosen.connect(self._choose)

        self.reference_swatch = ColourSwatch(self)
        self.target_swatch = ColourSwatch(self)
        self.reference_swatch.setToolTip("The source's average colour.")
        self.target_swatch.setToolTip("This image's average colour.")
        swatches = QHBoxLayout()
        swatches.addWidget(QLabel("Source average"))
        swatches.addWidget(self.reference_swatch)
        swatches.addSpacing(12)
        swatches.addWidget(QLabel("This image"))
        swatches.addWidget(self.target_swatch)
        swatches.addStretch()

        self.refusal = QLabel(self)
        self.refusal.setTextFormat(Qt.PlainText)
        self.refusal.setWordWrap(True)
        self.refusal.hide()

        form = QFormLayout()
        form.addRow(self.preset_row)
        form.addRow("&Source", self.source)
        form.addRow(swatches)
        form.addRow(self.refusal)
        form.addRow("Strength", self._field("strength", "Strength"))
        keep = self._field("keep_brightness", "Keep brightness")
        keep.setText("Keep brightness")
        form.addRow(keep)

        self.preview_box = None
        if document is not None:
            self.preview_box = preview_checkbox(
                operation, self._values, document, self._push_preview, always=True,
            )
        buttons = self._make_buttons()
        #: None in the Effect Brush's window, which has no OK.
        self._ok = buttons.button(QDialogButtonBox.Ok)
        title = plain_title(operation.title, operation.name)
        self.help_button = install_help_button(
            self, buttons, operation.help_entries, title=title, summary=operation.status_tip,
            page=operation.help_page, find=title,
        )

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addStretch()
        if self.preview_box is not None:
            layout.addWidget(self.preview_box)
        layout.addWidget(buttons)
        self._show_target()
        self._sync()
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

    def _set_ok_enabled(self, enabled: bool) -> None:
        if self._ok is not None:
            self._ok.setEnabled(enabled)

    def _field(self, name: str, label: str) -> QWidget:
        option = self._schema[name]
        field = field_for_option(
            option, self._values[name], lambda value: self._edit(name, value),
            allow_slider=True, unit_beside=True,
        )
        field.setObjectName(name)
        field.setAccessibleName(label)
        field.setToolTip(option_tooltip(option.tip))
        field.setStatusTip(option.tip)
        self.fields[name] = field
        return field

    def _show_target(self) -> None:
        colour = None
        if self._document is not None:
            colour = _mean_rgba(target_moments(self._document))
        self.target_swatch.setVisible(colour is not None)
        if colour is not None:
            self.target_swatch.set_colour(colour)

    def _choose(self, source) -> None:
        if source is None:
            self._set_reference(self._held)
            return
        try:
            with progress.open_progress(self, "Measuring source") as reporter:
                reporter.report(0, 2)
                snapshot = source.load()
                reporter.report(1, 2)
                moments = moments_of_rgba(snapshot.rgba)
                reporter.report(2, 2)
        except Cancelled:
            self.source.revert()
            return
        except Exception as exc:  # noqa: BLE001, a failed load keeps the previous choice
            self.source.revert()
            self.refusal.setText(f"{LOAD_FAILED} {exc}".strip())
            self.refusal.show()
            return
        if moments.is_empty:
            self.source.accept_current()
            self._set_reference((), refusal=NO_VISIBLE_PIXEL)
            return
        self.source.accept_current()
        self._set_reference(self._schema["reference"].clamp(value_from_moments(moments)))

    def _set_reference(self, value, *, refusal: str = "") -> None:
        self._values["reference"] = value
        self.refusal.setText(refusal)
        self.refusal.setVisible(bool(refusal))
        self._changed()

    def _edit(self, name: str, value) -> None:
        self._values[name] = self._schema[name].clamp(value)
        self._changed()

    def _apply_preset(self, values: dict) -> None:
        self._put(values, source=True)

    def _put(self, values: dict, *, source: bool) -> None:
        for name, value in values.items():
            self._values[name] = self._schema[name].clamp(value)
        for name, field in self.fields.items():
            field.show_value(self._values[name])
        if source:
            self._show_reference()
        self._changed()

    def _show_reference(self) -> None:
        if self._values["reference"]:
            # A preset's reference stands in for whatever source was picked.
            self._held = self._values["reference"]
            self.source.show_held(STORED_REFERENCE)
        else:
            self.source.show_prompt()
        self.refusal.hide()

    def _restore_defaults(self) -> None:
        self._apply_preset(self._defaults)

    def _changed(self) -> None:
        self.preset_row.sync(self._values)
        self._sync()
        self._values_changed()
        self._push_preview()

    # ------------------------------------------------------------------
    # The Effect Brush's settings window (`ui/brush_host.py`)
    # ------------------------------------------------------------------

    def _land_values(self, values: dict) -> None:
        """A resync or Revert: the Source combo moves only with the reference,
        so a Strength stored elsewhere leaves the chosen source showing."""
        self._put(values, source="reference" in values)

    def _renew_counts(self) -> None:
        """This image's average, after the image moved."""
        self._show_target()

    def take_inputs(self, extra: dict) -> None:
        """List the images and layers open now. A chosen source that is gone
        gives way to the reference it left, which stays stored."""
        if "sources" in extra and not self.source.set_sources(extra["sources"]):
            if self._values["reference"]:
                self._held = self._values["reference"]
                self.source.show_held(STORED_REFERENCE)

    def _sync(self) -> None:
        reference = self._values["reference"]
        self._set_ok_enabled(bool(reference))
        colour = _mean_rgba(moments_from_value(reference))
        self.reference_swatch.setVisible(colour is not None)
        if colour is not None:
            self.reference_swatch.set_colour(colour)

    def _push_preview(self) -> None:
        if self._preview is not None:
            spec = None
            if self._values["reference"] and previewing(self.preview_box):
                spec = preview_for(
                    self._operation, self.values(), self._document, layers=self._layers
                )
            self._preview(spec)

    def values(self) -> dict:
        return dict(self._values)


__all__ = ["LOAD_FAILED", "MatchColoursDialog", "NO_VISIBLE_PIXEL", "STORED_REFERENCE"]
