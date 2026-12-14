"""Threshold's generated form with an input plot and palette-aware readouts.

Preview and OK validate the draft against the receiving document. The palette
index readouts are not draft values: Auto must resolve independently on every
receiving image, including when a preset or macro is reused elsewhere.

The plot counts selected input from the active layer, even when the preview
covers more layers. Its cache lives with the draft; dragging the cutoff or
changing an output moves the preview without asking for another histogram.
Opened modally the image cannot move under it. The Effect Brush's settings
window is the modeless case: it counts afresh (`_renew_counts`) when it is
activated, or rebuilds a showing preview, after the image moved.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QPushButton

from daubed.core import threshold
from daubed.core.options import ColourOption, IndexOption
from daubed.ops.over_layers import layers_refusal
from daubed.ops.threshold import ThresholdOperation
from daubed.ui.dither_dialog import _OpaqueColourButton
from daubed.ui.histogram_view import HistogramView
from daubed.ui.operation_dialog import OperationDialog, preview_checkbox

INDEX_FIELDS = ("low_index", "high_index")
COLOUR_FIELDS = ("low_colour", "high_colour")
CUTOFF_TIP = (
    "Active layer input, limited to the selection when present. "
    "Drag to change the cutoff. Below goes left; at or above goes right."
)
PLOT_SAMPLE_LIMIT = 262_144


class ThresholdDialog(OperationDialog):
    def __init__(
        self, operation: ThresholdOperation, document=None, parent=None, *, preview=None,
        layers=None, primary=None, secondary=None,
    ) -> None:
        layers = None if layers is None else tuple(layers)
        super().__init__(operation, document, parent, preview=preview, layers=layers)
        self._palette = None if document is None else document.palette
        self._auto_indices = None
        if self._palette is not None:
            auto = threshold.AUTO_INDEX
            self._auto_indices = threshold.resolve_indexed_endpoints(self._palette, auto, auto)

        layout = self.layout()
        form = layout.itemAt(0).layout()
        source_row, _ = form.getWidgetPosition(self._rows["source"])
        self.source_hint = self._note()
        form.insertRow(source_row + 1, self.source_hint)
        self.histogram = HistogramView(self)
        self._histogram_cache = (
            None if document is None
            else threshold.ThresholdHistogramCache(document, max_samples=PLOT_SAMPLE_LIMIT)
        )
        self._histogram_source = None
        self.histogram.setAccessibleName("Threshold input histogram")
        self.histogram.setToolTip(CUTOFF_TIP)
        self.histogram.marker_dragged.connect(self._drag_cutoff)
        if document is not None:
            form.insertRow(source_row + 2, self.histogram)
        else:
            self.histogram.hide()

        if self._palette is not None:
            form.addRow(self._note("An output index with zero alpha makes pixels transparent."))
        self._drawing_values, tip = self._drawing_snapshot(primary, secondary)
        self.use_drawing_button = QPushButton("Use Drawing Colours", self)
        self.use_drawing_button.setAutoDefault(False)
        self.use_drawing_button.setToolTip(tip)
        self.use_drawing_button.setEnabled(bool(self._drawing_values))
        self.use_drawing_button.clicked.connect(self._use_drawing_colours)
        form.addRow("", self.use_drawing_button)

        self.refusal = self._note()
        layout.insertWidget(layout.count() - 1, self.refusal)
        self._refresh_readouts()

    def _note(self, text: str = "") -> QLabel:
        label = QLabel(text, self)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        return label

    def _make_preview_box(self):
        if self._document is None:
            return None
        return preview_checkbox(
            self._operation, self._values, self._document, self._push_preview, always=True,
        )

    def _make_field(self, option, state):
        if isinstance(option, ColourOption):
            field = _OpaqueColourButton()
            field.setAutoDefault(False)
            field.setAccessibleName(f"{option.label} RGB")
            field.show_value(state.value)
            field.colour_changed.connect(lambda value: self._set_value(option.name, value))
        else:
            field = super()._make_field(option, state)
            if isinstance(option, IndexOption):
                field.setSpecialValueText("Auto")
                field.setAccessibleName(f"{option.label} index")
        return field

    def _drawing_snapshot(self, primary, secondary) -> tuple[dict, str]:
        if self._document is not None:
            swatches = (primary, secondary)
            if self._palette is not None:
                if all(
                    type(index) is int and 0 <= index < len(self._palette) for index in swatches
                ):
                    return dict(zip(INDEX_FIELDS, swatches)), (
                        "Copy the primary and secondary palette indices to Below and At or above."
                    )
            elif all(isinstance(colour, tuple) and len(colour) == 4 for colour in swatches):
                return dict(zip(COLOUR_FIELDS, ((*colour[:3], 255) for colour in swatches))), (
                    "Copy primary RGB to Below and secondary RGB to At or above, ignoring drawing "
                    "alpha."
                )
        return {}, "Both drawing swatches must be available for this image."

    def _use_drawing_colours(self) -> None:
        # The Effect Brush's window may have stayed open while they changed.
        self._refresh_inputs()
        if self._drawing_values:
            self._apply_preset(self._drawing_values)

    def _settle(self) -> None:
        # The base settles once before the extra readouts have been installed.
        if hasattr(self, "refusal"):
            self._refresh_readouts()
        super()._settle()

    def _refresh_readouts(self) -> None:
        source = self._values["source"]
        if source != "alpha":
            hint = "Fully transparent pixels are excluded and stay unchanged."
        elif self._palette is not None:
            hint = (
                "Alpha includes fully transparent pixels. Output opacity comes from the chosen "
                "indices."
            )
        elif self._document is not None:
            hint = "Alpha includes fully transparent pixels and writes opaque colour."
        else:
            hint = "Alpha includes fully transparent pixels."
        if self._histogram_cache is not None:
            scope = (
                "Active layer input (sampled)."
                if self._histogram_cache.sampled
                else "Active layer input."
            )
            hint = f"{scope} {hint}"
            if self._histogram_source != source:
                self.histogram.set_histogram(self._histogram_cache.counts(source))
                self._histogram_source = source
        self.source_hint.setText(hint)
        self.histogram.set_markers(
            {"cutoff": (self._values["cutoff"], self.palette().highlight().color())}
        )
        if self._auto_indices is not None:
            for name, auto in zip(INDEX_FIELDS, self._auto_indices):
                index = self._values[name]
                automatic = index == threshold.AUTO_INDEX
                readout = f"Index {auto}" if automatic else ""
                resolved = auto if automatic else index
                if 0 <= resolved < len(self._palette) and self._palette.entries[resolved, 3] == 0:
                    readout = f"{readout} (transparent)" if readout else "Transparent output"
                self._rows[name].unit_label.setText(readout)
        reason = self._run_refusal()
        self.refusal.setText(reason)
        self.refusal.setVisible(bool(reason))
        self._set_ok_enabled(not reason)

    def _drag_cutoff(self, _key: str, level: float) -> None:
        value = round(level)
        if value != self._values["cutoff"]:
            self._resettable["cutoff"][1].show_value(value)
            self._set_value("cutoff", value)

    def _run_refusal(self) -> str:
        if self._document is None:
            return ""
        if self._layers:
            return layers_refusal(self._operation, self._document, self._layers, self._values)
        verdict = self._operation.can_run(self._document, self._values)
        return "" if verdict.enabled else verdict.reason

    def accept(self) -> None:
        if not self._run_refusal():
            super().accept()

    # ------------------------------------------------------------------
    # The Effect Brush's settings window (`ui/brush_host.py`)
    # ------------------------------------------------------------------

    def _draft_refusal(self) -> str:
        """Shown in this dialog's own label."""
        return self._run_refusal()

    def _renew_counts(self) -> None:
        """Count the plot again after the image moved."""
        super()._renew_counts()
        if self._histogram_cache is not None:
            self._histogram_cache = threshold.ThresholdHistogramCache(
                self._document, max_samples=PLOT_SAMPLE_LIMIT,
            )
            self._histogram_source = None
        self._refresh_readouts()

    def take_inputs(self, extra: dict) -> None:
        """Take the drawing colours as they are now."""
        self._drawing_values, tip = self._drawing_snapshot(
            extra.get("primary"), extra.get("secondary"),
        )
        self.use_drawing_button.setToolTip(tip)
        self.use_drawing_button.setEnabled(bool(self._drawing_values))
