"""Hue / Saturation's hand-built dialog: a Method combo, a range selector (All,
then the six hue ranges), four sliders re-pointed at whichever range is
showing, and, for a range, its bounds on a draggable hue bar with the result
drawn beneath it, its saturation and lightness bands on two more bars, and
one line stating the whole range in words. Method is one value for the whole edit, so it sits above
Range and never changes with it.

**One set of four fields, re-pointed on a range switch**, the way Levels
re-points its fields at a channel, rather than twenty-eight fields with twenty-four
hidden. Every value is stored through the operation's own `clamp`, so what is
previewed is what `set_option` will commit.

**The bar's own spectrum is the input strip.** Under it, the output strip is
that same spectrum pushed through the operation's `preview_transform`, so it
cannot show a different result from the preview or from `apply`: it is the
whole edit (All and every range), not only the range showing. With a band set,
both strips sample the spectrum inside the bands (`banded_spectrum`), since a
full-strength spectrum would show a pale-only range changing nothing.

**The hue bar centres on the range showing**: on a range switch and whenever
the range's bounds change outside a drag (a preset, Restore Defaults). The
bar re-centres itself on release when a drag leaves the range clipped, and
the output strip follows every move through `view_changed`.

**The bar draws `normalised_bounds`**, the bounds the maths actually uses, so
a core plus falloffs wider than the circle shows its falloffs shrunk rather
than overlapping.

**A preset sets any value, in any range**, so it lands through one
`_apply_preset`, as in Levels. Showing a range changes no value, so it tells
the preset row nothing.

**A core edge dragged past the other swaps roles with it**, a rule the bars
own (`ui/hue_range_bar.py`), since only they see the pointer's unreduced
travel. The dialog stores what they report.

**A preset missing a band key reads it as no limit**, not as "leave it": a
preset saved before bands existed, or a hand-written partial one, says
nothing about bands, and the only honest reading of that is no band. The
operation's `legacy_preset_defaults` fills them on load, so the preset row
also sees them and drops to Custom once a band is then set.

**Each field's reset button resets one value: that knob in the showing
range**, named when it is pressed, so it never touches another range, All,
or the showing range's bounds.

**The Aim row (`ui/aim_row.py`) solves the showing section's sliders** onto
a target and lands them through `_apply_preset`, one edit like a preset. It
sits below the range widgets, which hold their space when hidden, so neither
moves the other. It is left out (`aim=False`) where the dialog edits Effect
Brush settings: the brush paints locally, but an Aim would measure the layer.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QRectF, QSize
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from daubed.core.palette_ops import RANGE_NAMES, HueRangeBounds, normalised_bounds
from daubed.ops.aim import (
    EMPTY_RANGE,
    hue_saturation_aim,
    hue_saturation_now,
    hue_saturation_region,
)
from daubed.ops.hue_saturation import (
    BAND_KNOBS,
    BAND_NAMES,
    BOUNDS_KNOBS,
    DELTA_KNOBS,
    RANGE_LABELS,
    band_option_name,
    option_name,
)
from daubed.ops.shift_to_target import NOTHING_TO_MEASURE_REASON, samples_of
from daubed.ui.aim_row import NO_DOCUMENT, AimRow
from daubed.ui.brush_host import BrushHost
from daubed.ui.dialog_help import install_help_button, plain_title
from daubed.ui.gradient_bars import LIVE_GRADIENTS, ramp_stops
from daubed.ui.hue_range_bar import (
    SPECTRUM,
    BandRangeBar,
    HueRangeBar,
    banded_spectrum,
    spectrum_rgb,
)
from daubed.ui.operation_dialog import preview_checkbox, previewing
from daubed.ui.option_fields import (
    ValueResetButton,
    align_unit_labels,
    field_for_option,
    format_value,
    option_row,
)
from daubed.ui.preset_row import PresetRow

MASTER = "master"

#: The selector's entries, in order: All, then the ranges in hue order.
SECTIONS = (MASTER, *RANGE_NAMES)
#: The master entry reads "All" since it moves every hue at once. Only the
#: label changed: the `master` key and its option names are what presets store.
SECTION_TITLES = {MASTER: "All", **RANGE_LABELS}

#: Appended to a range's entry while any of its deltas is non-zero, so an edit
#: in a range that is not showing is still visible.
EDITED_MARK = " *"

KNOB_TITLES = {
    "hue": "Hue", "saturation": "Saturation", "lightness": "Lightness", "midtones": "Midtones"
}

#: The row label beside each band bar.
BAND_TITLES = {"saturation": "Saturation", "lightness": "Lightness"}


def _falloff_words(below: int, above: int) -> str:
    if below and above:
        return f", falloff {below} below and {above} above"
    if below:
        return f", falloff {below} below"
    if above:
        return f", falloff {above} above"
    return ""


def range_readout(bounds: HueRangeBounds, bands: dict) -> str:
    """The whole range in words: hue core and falloffs, then each band, `any`
    when it is full width. `bands` maps a band name to its four knob values."""
    start, end = round(bounds.core_start), round(bounds.core_end)
    left, right = round(bounds.falloff_left), round(bounds.falloff_right)
    falloff = f"falloff {left} and {right}" if left or right else "no falloff"
    parts = [f"Hue {start} to {end} deg, {falloff}."]
    for band in BAND_NAMES:
        low, high, below, above = bands[band]
        low, high = sorted((low, high))
        title = BAND_TITLES[band]
        if low <= 0 and high >= 100:
            parts.append(f"{title} any.")
        else:
            # A falloff past either end of 0..100 reaches no colour, so it goes unsaid.
            below, above = (below if low > 0 else 0), (above if high < 100 else 0)
            parts.append(f"{title} {low} to {high} %{_falloff_words(below, above)}.")
    return " ".join(parts)


class HueOutputStrip(QWidget):
    """One colour per degree, drawn across the same column as `HueRangeBar`'s
    spectrum (same margins, same width, same window onto the circle) so each
    output sits under its input."""

    STRIP_HEIGHT = 16

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._view = 0
        self._colours = SPECTRUM.copy()
        self.setMinimumSize(180 + 2 * HueRangeBar.MARGIN, self.STRIP_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(360 + 2 * HueRangeBar.MARGIN, self.STRIP_HEIGHT)

    def set_colours(self, rgb) -> None:
        """Show `rgb`, 360 `(r, g, b)` rows, one per input hue."""
        self._colours = np.asarray(rgb, dtype=np.uint8).reshape(360, 3).copy()
        self.update()

    def colours(self) -> np.ndarray:
        return self._colours.copy()

    def set_view_start(self, view: int) -> None:
        """Start the strip at hue `view`, as `HueRangeBar.view_changed` says."""
        self._view = int(view) % 360
        self.update()

    def view_start(self) -> int:
        return self._view

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        left = float(HueRangeBar.MARGIN)
        width = max(1.0, self.width() - 2.0 * HueRangeBar.MARGIN)
        for hue, (red, green, blue) in enumerate(self._colours.tolist()):
            column = (hue - self._view) % 360
            x0 = left + width * column / 360.0
            x1 = left + width * (column + 1) / 360.0
            painter.fillRect(
                QRectF(x0, 0.0, x1 - x0, float(self.STRIP_HEIGHT)), QColor(red, green, blue)
            )
        painter.end()


class HueSaturationDialog(BrushHost, QDialog):
    """Meets `ui/custom_dialogs.py`'s contract: construct, `exec_()`,
    `values()`. `preview` is handed a spec on open and on every change."""

    def __init__(self, operation, document=None, parent=None, *, preview=None, layers=None,
                 pick=None, aim=True) -> None:
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self._operation = operation
        self._document = document
        self._preview = preview
        #: The selected layers' indices a run covers, or None for the active one.
        self._layers = layers
        self._values: dict = dict(operation.options)
        #: None when the operation previews nothing at its opening values.
        self.preview_box = preview_checkbox(operation, self._values, document, self._push_preview)
        self.preset_row = PresetRow(operation, lambda: dict(self._values), self._apply_preset, self)
        self._section = MASTER
        #: Set by a range switch, so the next refresh centres the hue bar.
        self._recentre = True

        self.range_combo = QComboBox()
        for section in SECTIONS:
            self.range_combo.addItem(SECTION_TITLES[section], section)
        self.range_combo.currentIndexChanged.connect(self._on_section_changed)

        #: `{knob: field}`, built from Master's options, whose ranges and
        #: gradient bars every range's options share.
        self.fields: dict = {}
        #: `{knob: button}`, each resetting its knob in the showing range.
        self.reset_buttons: dict = {}
        schema = {option.name: option for option in operation.options_schema()}
        #: The Method combo. Kept out of `fields` and `reset_buttons`: it is
        #: one value for the whole edit, never re-pointed by Range.
        self.method_field = field_for_option(
            schema["method"], self._values["method"], self._on_method_changed
        )
        form = QFormLayout()
        form.addRow("Preset", self.preset_row)
        form.addRow("Method", self.method_field)
        form.labelForField(self.method_field).setBuddy(self.method_field)
        form.addRow("Range", self.range_combo)
        for knob in DELTA_KNOBS:
            self.fields[knob] = field_for_option(
                schema[knob],
                self._values[knob],
                lambda value, knob=knob: self._edit(knob, value),
                allow_slider=True,
                unit_beside=True,
            )
            self.reset_buttons[knob] = ValueResetButton(lambda knob=knob: self._reset(knob))
            row = option_row(self.fields[knob], schema[knob], self.reset_buttons[knob])
            form.addRow(KNOB_TITLES[knob], row)
            form.labelForField(row).setBuddy(self.fields[knob])
        align_unit_labels(
            field.unit_label for field in self.fields.values() if field.unit_label is not None
        )

        # The ? popup's own words, so hover and help never disagree.
        help_text = {entry.label: entry.text for entry in operation.help_entries()}
        self.range_bar = HueRangeBar()
        self.range_bar.setToolTip(help_text["Hue bar"])
        self.range_bar.bounds_dragged.connect(self._on_bounds_dragged)
        self.output_strip = HueOutputStrip()
        self.output_strip.setToolTip(help_text["Result strip"])
        self.range_bar.view_changed.connect(self.output_strip.set_view_start)
        #: `{band: BandRangeBar}`, each editing the showing range's band.
        self.band_bars: dict = {}
        #: `{band: row}`, each band bar with its label, shown and hidden whole.
        self.band_rows: dict = {}
        for band in BAND_NAMES:
            bar = BandRangeBar(band)
            bar.bounds_dragged.connect(lambda *b, band=band: self._on_band_dragged(band, *b))
            label = QLabel(BAND_TITLES[band])
            label.setBuddy(bar)
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(label)
            row_layout.addWidget(bar, 1)
            self.band_bars[band] = bar
            self.band_rows[band] = row
        width = max(
            row.layout().itemAt(0).widget().sizeHint().width() for row in self.band_rows.values()
        )
        for row in self.band_rows.values():
            row.layout().itemAt(0).widget().setFixedWidth(width)
        #: The whole showing range in words, held at three lines (its longest
        #: text, both bands with both falloffs) so a drag that rewraps it never
        #: resizes the dialog under the pointer.
        self.readout = QLabel()
        self.readout.setWordWrap(True)
        self.readout.setFixedHeight(3 * self.readout.fontMetrics().lineSpacing() + 2)
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        # Hidden on All with their space given back (about 200 px), so the
        # dialog fits a short screen; picking a range grows it again.
        self._range_widgets = (
            self.range_bar,
            self.output_strip,
            *self.band_rows.values(),
            self.readout,
        )

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.range_bar)
        layout.addWidget(self.output_strip)
        for row in self.band_rows.values():
            layout.addWidget(row)
        layout.addWidget(self.readout)
        #: The Aim row, or None where aiming would mislead (Effect Brush Settings).
        self.aim_row = None
        if aim:
            self.aim_row = AimRow(
                self._aim_figures, self._aim_at, pick=pick, region_name=self._aim_region_name
            )
            self.aim_row.toggle.setToolTip(help_text["Aim"])
            layout.addWidget(self.aim_row)

        buttons = self._make_buttons()
        #: The **?** button, explaining each control (`ui/dialog_help.py`).
        self.help_button = install_help_button(
            self,
            buttons,
            operation.help_entries(),
            title=plain_title(operation.title, operation.name),
            summary=operation.status_tip,
            page=operation.help_page,
            find=plain_title(operation.title, operation.name),
        )
        if self.preview_box is not None:
            layout.addWidget(self.preview_box)
        layout.addWidget(buttons)

        self._refresh()
        # Pushed before showing: the fields open on the last-used values, so
        # waiting for an edit would preview the unedited image beside them.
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

    def view_state(self):
        """The range showing, for the Effect Brush's settings window."""
        return self._section

    def restore_view_state(self, state) -> None:
        index = self.range_combo.findData(state)
        if index >= 0:
            self.range_combo.setCurrentIndex(index)

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------

    def _field_name(self, knob: str) -> str:
        """The option a delta field edits: Master's own name, or the range's."""
        return knob if self._section == MASTER else option_name(self._section, knob)

    def _bounds(self, section: str) -> HueRangeBounds:
        return HueRangeBounds(*(self._values[option_name(section, knob)] for knob in BOUNDS_KNOBS))

    def _is_edited(self, section: str) -> bool:
        return any(self._values[option_name(section, knob)] != 0 for knob in DELTA_KNOBS)

    def _set(self, name: str, value) -> None:
        self._values[name] = self._operation.find_option(name).clamp(int(round(float(value))))

    def _edit(self, knob: str, value) -> None:
        """A slider or spin box edit, landing on the showing range."""
        self._set(self._field_name(knob), value)
        self._changed()

    def _band(self, section: str, band: str) -> tuple[int, ...]:
        return tuple(self._values[band_option_name(section, band, knob)] for knob in BAND_KNOBS)

    def _on_bounds_dragged(
        self, core_start: int, core_end: int, falloff_left: int, falloff_right: int
    ) -> None:
        bounds = (core_start, core_end, falloff_left, falloff_right)
        for knob, value in zip(BOUNDS_KNOBS, bounds):
            self._set(option_name(self._section, knob), value)
        self._changed()

    def _on_band_dragged(self, band: str, low: int, high: int, below: int, above: int) -> None:
        for knob, value in zip(BAND_KNOBS, (low, high, below, above)):
            self._set(band_option_name(self._section, band, knob), value)
        self._changed()

    def _on_method_changed(self, value) -> None:
        self._values["method"] = self._operation.find_option("method").clamp(value)
        self._changed()

    def _on_section_changed(self, index: int) -> None:
        self._section = self.range_combo.itemData(index)
        self._recentre = True
        self._refresh()
        self._refresh_aim()
        self._fit_height()

    def _fit_height(self) -> None:
        """Take the dialog to its laid-out height, keeping the width: the
        range area comes and goes with Range, and only growing is automatic.
        A dialog grown past the screen's foot moves up, keeping OK reachable."""
        if not self.isVisible():
            return
        self.layout().activate()
        self.resize(self.width(), self.sizeHint().height())
        area = self.screen().availableGeometry()
        frame = self.frameGeometry()
        if frame.bottom() > area.bottom():
            self.move(self.x(), max(area.top(), area.bottom() - frame.height() + 1))

    def _refresh_aim(self) -> None:
        if getattr(self, "aim_row", None) is not None:
            self.aim_row.refresh()

    def _aim_figures(self, kind):
        """The showing section's region under the current edit, or why there
        is none to measure."""
        if self._document is None:
            return NO_DOCUMENT
        samples = samples_of(self._document)
        if samples.is_empty:
            return NOTHING_TO_MEASURE_REASON
        if hue_saturation_region(self._values, self._section, samples).is_empty:
            return EMPTY_RANGE
        return hue_saturation_now(self._values, self._section, samples, kind)

    def _aim_region_name(self) -> str:
        """What `_aim_figures` measures, in words: `samples_of` reads the
        palette weighted by use on an indexed image, else the active layer
        within any selection, and a range weights that by its reach."""
        document = self._document
        if document is None:
            return ""
        if document.palette is not None:
            whole = "the image's colours"
        elif document.selection is not None:
            whole = "the selection on the active layer"
        else:
            whole = "the active layer"
        if self._section == MASTER:
            return whole
        return f"the {SECTION_TITLES[self._section]} in {whole}"

    def _aim_at(self, target):
        """Solve the showing section's sliders onto `target` and set them as
        one edit, through the preset path."""
        if self._document is None:
            return None
        changed, solution = hue_saturation_aim(
            self._values, self._section, samples_of(self._document), target
        )
        if changed:
            self._apply_preset(changed)
        return solution

    def _restore_defaults(self) -> None:
        for option in self._operation.options_schema():
            self._values[option.name] = option.default
        self._changed()

    def _reset(self, knob: str) -> None:
        """`knob` in the showing range back to its default, and nothing else.
        A reset that changes nothing still re-shows the fields, replacing any
        uncommitted text, but pushes no preview."""
        name = self._field_name(knob)
        option = self._operation.find_option(name)
        default = option.clamp(option.default)
        changed = self._values[name] != default
        self._values[name] = default
        if changed:
            self._changed()
        else:
            self._refresh()

    def _apply_preset(self, values: dict) -> None:
        """Set each key a chosen preset holds, leaving the rest as they are. A
        preset lacking band or Midtones keys gets no limits or zero Midtones
        on load, through the operation's `legacy_preset_defaults`."""
        for name, value in values.items():
            self._values[name] = self._operation.find_option(name).clamp(value)
        self._changed()

    def _changed(self) -> None:
        self.preset_row.sync(self._values)
        self._refresh()
        self._refresh_aim()
        self._values_changed()
        self._push_preview()

    def values(self) -> dict:
        """The edited values, meaningful only after `exec_()` returns
        Accepted."""
        return dict(self._values)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        """Method, fields and their bars, selector marks, and for a range its
        bar and output strip."""
        self.method_field.show_value(self._values["method"])
        for knob, field in self.fields.items():
            field.show_value(self._values[self._field_name(knob)])
            # Set once from defaults at construction; Saturation's and
            # Lightness's follow Method, so each refresh re-asks.
            if field.gradient_name in LIVE_GRADIENTS:
                option = self._operation.find_option(knob)
                field.set_gradient(
                    ramp_stops(field.gradient_name, option.minimum, option.maximum, self._values)
                )
        for knob, button in self.reset_buttons.items():
            option = self._operation.find_option(self._field_name(knob))
            button.describe(
                f"Reset {KNOB_TITLES[knob]} for {SECTION_TITLES[self._section]} to default "
                f"({format_value(option, option.clamp(option.default))})"
            )
        for index, section in enumerate(SECTIONS):
            title = SECTION_TITLES[section]
            if section != MASTER and self._is_edited(section):
                title += EDITED_MARK
            self.range_combo.setItemText(index, title)

        showing_range = self._section != MASTER
        for widget in self._range_widgets:
            widget.setVisible(showing_range)
        if not showing_range:
            return
        title = SECTION_TITLES[self._section]
        shown = normalised_bounds(self._bounds(self._section))
        bar = self.range_bar
        bar.label = title
        before = bar.bounds()
        bar.set_bounds(shown.core_start, shown.core_end, shown.falloff_left, shown.falloff_right)
        if not bar.is_dragging() and (self._recentre or bar.bounds() != before):
            bar.centre_on_range()
            self._recentre = False

        bands = {band: self._band(self._section, band) for band in BAND_NAMES}
        middle = (shown.core_start + shown.core_width / 2.0) % 360.0
        pure = QColor.fromHsvF(middle / 360.0, 1.0, 1.0)
        gradients = {
            "saturation": [(0.0, QColor(128, 128, 128)), (1.0, pure)],
            "lightness": [(0.0, QColor(0, 0, 0)), (0.5, pure), (1.0, QColor(255, 255, 255))],
        }
        for band, band_bar in self.band_bars.items():
            band_bar.label = title
            band_bar.set_bounds(*bands[band])
            band_bar.set_stops(gradients[band])
        self.readout.setText(range_readout(shown, bands))

        sample = banded_spectrum(bands["saturation"][:2], bands["lightness"][:2])
        bar.set_spectrum(sample)
        transform = self._operation.preview_transform(self._values, self._document)
        self.output_strip.set_colours(transform(sample))

    def _push_preview(self) -> None:
        if self._preview is None:
            return
        if not previewing(self.preview_box):
            self._preview(None)
            return
        from daubed.core.preview import preview_for

        self._preview(
            preview_for(self._operation, self._values, self._document, layers=self._layers)
        )


__all__ = [
    "HueOutputStrip",
    "HueSaturationDialog",
    "SPECTRUM",
    "range_readout",
    "spectrum_rgb",
]
