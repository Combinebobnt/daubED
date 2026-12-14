"""Levels' hand-built dialog: a channel selector, an input histogram with
black, gamma and white markers, and an output histogram with its own two.

**Every value this dialog holds has already been through the operation's own
`clamp`.** Gamma is rounded on the way in, not on the way out, because
`run_operation` writes the accepted values back through `set_option`, which
rounds. A preview built from the unrounded drag value would then show one
gamma and commit another.

**Gamma is stored Paint.NET's way, on a 4-decimal grid, whichever way the box
is numbered.** `gamma_numbering` only changes what the box shows and what a
typed number means: under "photoshop" the box shows the reciprocal. A typed
or dragged gamma snaps to the 0.01 grid of the showing numbering, then
converts, and 4 stored decimals are what let every such value read back
exactly (`1 / 1.07` stored at 2 decimals would show 1.08). A stored value
made under the other numbering is off this one's grid, so the box shows it
to 3 decimals rather than hide up to 5 output levels at 2; showing it writes
nothing. That is why the gamma box is built here rather than by
`field_for_option`: its decimals change per value, and `setDecimals`
re-rounds and emits the box's value, which under "photoshop" would be read
back as a typed number and reverse the curve with no edit. Every
`setDecimals` and `setValue` on it runs with signals blocked, and
`valueChanged` is connected only once it shows its opening value.

**The input histogram is counted once, when the dialog opens.** Counting it
costs 120 ms at 5000x5000 (212 ms under a selection), fine for an open and
not fine per drag. Opened modally it cannot go stale, since the document
cannot move under it. The Effect Brush's settings window is the modeless
case: it counts again (`_renew_counts`) when it is activated, or rebuilds a
showing preview, after the image moved, and Auto reads that count too. The
output histogram is the input pushed through the table with `mapped_histogram`,
256 operations whatever the image size, so recounting the image on every drag
(the obvious implementation) is never needed.

**With RGB changes brightness only ticked and RGB showing, both plots are
luma**, since a pooled-channel plot pushed through a table no longer
describes a transform that scales the three channels together: the input is
the luma of what the channel tables produced, the output the luma of the
final colours. A colour channel's output plot is that channel of the final
colours, for the same reason; its input plot is unchanged. That cannot be a
table over a histogram, so the samples (`histogram.plot_samples`, capped at
`PLOT_SAMPLES` on truecolour) are taken once, lazily on the first such
refresh, collapsed to unique colours with summed weights, and re-mapped on
every change. The cost then scales with the
image's colour count, not 256 operations; a sprite holds few colours.

**A preset sets any of the twenty-one values, on any channel**, so it lands
through one `_apply_preset` that clamps what it holds and refreshes once, and
the row is told after every change, each of which ends in `_changed`. A preset
saved before the brightness-only option existed lacks that key and is taken as
holding it off. Showing a channel changes no value, so it tells the row
nothing. A hand-written preset can cross
a channel's input black and white, which the dialog's own edits never do: that
is left alone, since `levels_lut` widens it for the preview and `apply` alike.

**The master histogram is the three channels pooled, after each channel's
own table**, since the per-channel table runs first and the master acts on
what it produced. A master black point read off that plot therefore names a
level the master will actually see.

**Each field's reset button resets one value: that knob on the showing
channel**, named when it is pressed rather than when the button is built.
It stores the schema default as it is, without `_set`'s rule holding input
black and white apart, since a preset may already have crossed them and the
reset is not an edit of the other one; `levels_lut` widens a crossed pair.
"""

from __future__ import annotations

import math

import numpy as np
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
)

from daubed.core.histogram import (
    PLOT_SAMPLES,
    channel_histograms,
    luma_levels,
    mapped_histogram,
    plot_samples,
)
from daubed.core.levels import (
    BRIGHTNESS_ONLY,
    CHANNELS,
    KNOBS,
    auto_contrast_values,
    auto_values,
    black_point_values,
    brightness_only,
    channel_luts,
    grey_point_values,
    levels_transform,
    luts_from_values,
    white_point_values,
)
from daubed.ops.levels import (
    BRIGHTNESS_ONLY_TIP,
    GAMMA_NUMBERINGS,
    GAMMA_TIPS,
    PICK_TIPS,
    SHOWN_GAMMA_DECIMALS,
    shown_gamma,
    shown_gamma_decimals,
    stored_gamma,
)
from daubed.ui import modal_pick
from daubed.ui.brush_host import BrushHost
from daubed.ui.dialog_help import install_help_button, option_tooltip, plain_title
from daubed.ui.histogram_view import HistogramView
from daubed.ui.operation_dialog import preview_checkbox, previewing
from daubed.ui.option_fields import (
    RGB_TINTS,
    OptionDoubleSpinBox,
    ValueResetButton,
    ValueResetRow,
    field_for_option,
    format_value,
)
from daubed.ui.preset_row import PresetRow

#: What the channel selector reads for each channel.
CHANNEL_TITLES = {"rgb": "RGB", "red": "Red", "green": "Green", "blue": "Blue"}

#: Bar tint per channel. None paints the master in the palette's text colour.
CHANNEL_TINTS = {"rgb": None, **RGB_TINTS}

#: Marker fills: a black point, a white point and a grey gamma between them.
BLACK_FILL = QColor(0, 0, 0)
GAMMA_FILL = QColor(128, 128, 128)
WHITE_FILL = QColor(255, 255, 255)

INPUT_KNOBS = ("in_black", "gamma", "in_white")
OUTPUT_KNOBS = ("out_black", "out_white")

#: Short labels for the spin boxes, since the channel is named by the combo.
KNOB_TITLES = {
    "in_black": "Black",
    "gamma": "Gamma",
    "in_white": "White",
    "out_black": "Black",
    "out_white": "White",
}

#: The point pickers' status lines: while armed, and once set. Their
#: tooltips are `PICK_TIPS`, shared with the help popup.
PICK_PROMPTS = {
    "black": "Click a pixel that should be black, or press Esc.",
    "grey": "Click a pixel that should be grey, or press Esc.",
    "white": "Click a pixel that should be white, or press Esc.",
}
PICK_DONE = {
    "black": "Black point set on Red, Green and Blue.",
    "grey": "Grey point set on Red, Green and Blue.",
    "white": "White point set on Red, Green and Blue.",
}
PICK_SOLVERS = {
    "black": black_point_values,
    "grey": grey_point_values,
    "white": white_point_values,
}

#: A gamma marker never reaches either end of the span, where the log below
#: would be infinite. The option's own range clamps the result regardless.
_GAMMA_T_LIMIT = 1e-4


def gamma_marker_level(in_black: float, in_white: float, gamma: float) -> float:
    """Where the gamma marker sits: the input level that maps to half way.

    `t ** gamma = 0.5` gives `t = 0.5 ** (1 / gamma)`, so a gamma above 1
    (darker) moves the marker toward white, and dragging it toward black
    still brightens, as in every Levels dialog.
    """
    in_white = max(float(in_white), float(in_black) + 1.0)
    return float(in_black) + (in_white - float(in_black)) * 0.5 ** (1.0 / float(gamma))


def gamma_for_marker(in_black: float, in_white: float, level: float) -> float:
    """The inverse of `gamma_marker_level`, unclamped to the option range."""
    in_white = max(float(in_white), float(in_black) + 1.0)
    t = (float(level) - float(in_black)) / (in_white - float(in_black))
    t = min(1.0 - _GAMMA_T_LIMIT, max(_GAMMA_T_LIMIT, t))
    return math.log(0.5) / math.log(t)


class LevelsDialog(BrushHost, QDialog):
    """Meets `ui/custom_dialogs.py`'s contract: construct, `exec_()`,
    `values()`. `preview` is handed a spec on open and on every change.

    `gamma_numbering` is one of `GAMMA_NUMBERINGS`, how the Gamma box is
    numbered; anything else falls back to "paintnet"."""

    def __init__(
        self,
        operation,
        document=None,
        parent=None,
        *,
        preview=None,
        layers=None,
        gamma_numbering: str = "paintnet",
        pick=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self.gamma_numbering = (
            gamma_numbering if gamma_numbering in GAMMA_NUMBERINGS else "paintnet"
        )
        self._operation = operation
        self._document = document
        self._preview = preview
        #: The selected layers' indices a run covers, or None for the active one.
        self._layers = layers
        self._values: dict = dict(operation.options)
        #: None when the operation previews nothing at its opening values.
        self.preview_box = preview_checkbox(
            operation, self._values, document, self._push_preview
        )
        self.preset_row = PresetRow(
            operation, lambda: dict(self._values), self._apply_preset, self
        )
        self._channel = "rgb"
        self._count()
        #: `(unique RGB, weights)` for the brightness-mode plots, taken on the
        #: first refresh that needs them and never at open.
        self._luma_samples = None

        self.channel_combo = QComboBox()
        for channel in CHANNELS:
            self.channel_combo.addItem(CHANNEL_TITLES[channel], channel)
        self.channel_combo.currentIndexChanged.connect(self._on_channel_changed)

        self.input_view = HistogramView()
        self.input_view.marker_dragged.connect(self._on_input_marker)
        self.output_view = HistogramView()
        self.output_view.marker_dragged.connect(self._on_output_marker)

        #: `{knob: field}`. One set of five, re-pointed at whichever channel
        #: is showing rather than twenty fields with four of five hidden.
        self.fields: dict = {}
        #: `{knob: button}`, each resetting its knob on the showing channel.
        self.reset_buttons: dict = {}
        schema = {option.name: option for option in operation.options_schema()}
        for knob in KNOBS:
            option = schema[f"rgb_{knob}"]
            if knob == "gamma":
                self.fields[knob] = self._gamma_field(option)
            else:
                self.fields[knob] = field_for_option(
                    option,
                    self._values[f"rgb_{knob}"],
                    lambda value, knob=knob: self._edit(knob, value),
                )
            self.reset_buttons[knob] = ValueResetButton(lambda knob=knob: self._reset(knob))

        channel_row = QFormLayout()
        channel_row.addRow("Preset", self.preset_row)
        channel_row.addRow("Channel", self.channel_combo)
        #: Not in `fields`, whose keys `_refresh` maps to `{channel}_{knob}`.
        #: Shown on every channel: hiding it on Red would read as "off".
        self.mode_box = QCheckBox(schema[BRIGHTNESS_ONLY].label)
        self.mode_box.setToolTip(option_tooltip(BRIGHTNESS_ONLY_TIP))
        self.mode_box.setStatusTip(BRIGHTNESS_ONLY_TIP)
        self.mode_box.toggled.connect(self._on_mode_toggled)
        channel_row.addRow("", self.mode_box)

        layout = QVBoxLayout(self)
        layout.addLayout(channel_row)
        layout.addWidget(QLabel("Input"))
        layout.addWidget(self.input_view)
        layout.addLayout(self._field_row(INPUT_KNOBS))
        layout.addLayout(self._pick_row(pick))
        layout.addWidget(QLabel("Output"))
        layout.addWidget(self.output_view)
        layout.addLayout(self._field_row(OUTPUT_KNOBS))

        buttons = self._make_buttons()
        #: Beside Restore Defaults, as it replaces every value too; one menu
        #: button, since a button per command passed the 500 px cap (592).
        self.auto_button = buttons.addButton("Auto", QDialogButtonBox.ResetRole)
        self.auto_button.setToolTip(
            "Set the levels from this image, as Auto Contrast, Auto Level or "
            "Auto Level and Midtones does."
        )
        auto_menu = QMenu(self.auto_button)
        auto_menu.setToolTipsVisible(True)
        #: `{operation name: QAction}`, so a test can trigger an item unopened.
        self.auto_actions: dict = {}
        # The Tone menu's order, which is alphabetical.
        for name, title, tip, slot in (
            (
                "auto_contrast",
                "Auto Contrast",
                "Set the RGB black and white points from this image, as "
                "Adjustments > Tone > Auto Contrast does, keeping its colour. Every "
                "other level and gamma goes back to its default, and RGB changes "
                "brightness only is unticked so OK gives exactly that command's result.",
                self._auto_contrast,
            ),
            (
                "auto_level",
                "Auto Level",
                "Set each colour channel's black and white points from this image, "
                "as Adjustments > Tone > Auto Level does. Every other level and "
                "gamma goes back to its default.",
                self._auto,
            ),
            (
                "auto_level_midtones",
                "Auto Level and Midtones",
                "Set each colour channel's black and white points, and its gamma so "
                "its average lands on middle grey, from this image, as Adjustments > "
                "Tone > Auto Level and Midtones does. Every other level goes back to "
                "its default.",
                self._auto_midtones,
            ),
        ):
            action = auto_menu.addAction(title)
            action.setToolTip(option_tooltip(tip))
            action.setStatusTip(tip)
            action.triggered.connect(slot)
            self.auto_actions[name] = action
        self.auto_button.setMenu(auto_menu)
        #: The **?** button, explaining each control (`ui/dialog_help.py`).
        self.help_button = install_help_button(
            self,
            buttons,
            lambda: operation.help_entries(gamma_numbering=self.gamma_numbering),
            title=plain_title(operation.title, operation.name),
            summary=operation.status_tip,
            page=operation.help_page,
            find=plain_title(operation.title, operation.name),
        )
        if self.preview_box is not None:
            layout.addWidget(self.preview_box)
        layout.addWidget(buttons)

        self._refresh()
        # Connected only now, once the box shows its opening value with
        # signals blocked, so building it can never read as an edit.
        self.fields["gamma"].valueChanged.connect(lambda value: self._edit("gamma", value))
        # Pushed before the dialog is shown, since the fields open on the
        # last-used values: a preview waiting for the first edit would show
        # the unedited image beside controls that already say otherwise.
        self._push_preview()

    def _make_buttons(self) -> QDialogButtonBox:
        """OK, Cancel and Restore Defaults, wired; Auto is added to the box after."""
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self._restore_defaults
        )
        return buttons

    def _count(self) -> None:
        """Count the image's three channels, what both plots and Auto read."""
        if self._document is None:
            self._histograms = np.zeros((3, 256), dtype=np.int64)
        else:
            self._histograms = channel_histograms(self._document)

    def _gamma_field(self, option) -> OptionDoubleSpinBox:
        """The Gamma box, unconnected and showing nothing yet: `_refresh` sets
        its decimals and value with signals blocked."""
        field = OptionDoubleSpinBox()
        field.setRange(option.minimum, option.maximum)
        field.setSingleStep(option.single_step)
        # Without this the box reports every keystroke, so typing "1.25" walks the
        # preview through 1, then 1.2, then 1.25.
        field.setKeyboardTracking(False)
        tip = GAMMA_TIPS[self.gamma_numbering]
        field.setToolTip(option_tooltip(tip))
        field.setStatusTip(tip)
        return field

    def _pick_row(self, pick) -> QVBoxLayout:
        """Black, Grey and White point pickers sampling the original active
        layer, sharing one grab armed by whichever button was pressed. The
        status sits on its own line, since beside the buttons it widened the
        dialog past its cap."""
        self._pick = pick
        self._pick_kind = None
        self._pick_grab = modal_pick.ModalPickGrab(self, self._finish_pick)
        reason = ""
        if pick is None:
            reason = "Picking needs the live image."
        elif not modal_pick.picking_supported():
            reason = "Picking needs X11 (xcb)."
        self.pick_status = QLabel(reason)
        self.pick_status.setWordWrap(True)
        # One line reserved, so the first prompt does not grow the dialog.
        self.pick_status.setMinimumHeight(self.pick_status.fontMetrics().lineSpacing())
        #: `{"black" | "grey" | "white": button}`.
        self.pick_buttons: dict = {}
        row = QHBoxLayout()
        row.addWidget(QLabel("Pick from image:"))
        for kind, tip in PICK_TIPS.items():
            button = QPushButton(kind.title())
            button.setAutoDefault(False)
            button.setEnabled(not reason)
            button.setToolTip(reason or option_tooltip(tip))
            button.setStatusTip(tip)
            button.clicked.connect(lambda _checked=False, kind=kind: self._start_pick(kind))
            self.pick_buttons[kind] = button
            row.addWidget(button)
        row.addStretch(1)
        column = QVBoxLayout()
        column.addLayout(row)
        column.addWidget(self.pick_status)
        return column

    def _start_pick(self, kind: str) -> None:
        if not self.pick_buttons[kind].isEnabled():
            return
        self._pick_kind = kind
        self.pick_status.setText(
            PICK_PROMPTS[kind] if self._pick_grab.start() else modal_pick.GRAB_FAILED
        )

    def _finish_pick(self, point) -> None:
        if point is None:
            self.pick_status.setText("Pick cancelled.")
            return
        rgba = self._pick(point)
        if rgba is None:
            self.pick_status.setText("Click a pixel in the image.")
            return
        try:
            values = PICK_SOLVERS[self._pick_kind](self._values, rgba)
        except ValueError as refusal:
            self.pick_status.setText(str(refusal))
            return
        # One update and one refresh, never `_apply_preset`, which would
        # untick the brightness-only box.
        self._values.update(values)
        self._changed()
        self.pick_status.setText(PICK_DONE[self._pick_kind])

    def _field_row(self, knobs) -> QHBoxLayout:
        row = QHBoxLayout()
        for knob in knobs:
            label = QLabel(KNOB_TITLES[knob])
            label.setBuddy(self.fields[knob])
            row.addWidget(label)
            row.addWidget(ValueResetRow(self.fields[knob], self.reset_buttons[knob]))
        row.addStretch(1)
        return row

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------

    def _name(self, knob: str) -> str:
        return f"{self._channel}_{knob}"

    def _value(self, knob: str) -> float:
        return self._values[self._name(knob)]

    def _set(self, knob: str, value) -> None:
        """Store one knob on the showing channel, through the operation's own
        clamp, holding the input black and white at least a level apart."""
        if knob == "in_black":
            value = min(float(value), float(self._value("in_white")) - 1.0)
        elif knob == "in_white":
            value = max(float(value), float(self._value("in_black")) + 1.0)
        if knob != "gamma":
            value = int(round(float(value)))
        name = self._name(knob)
        self._values[name] = self._operation.find_option(name).clamp(value)

    def _edit(self, knob: str, value) -> None:
        """A spin box edit. Gamma's arrives in the showing numbering."""
        if knob == "gamma":
            value = stored_gamma(value, self.gamma_numbering)
        self._set(knob, value)
        self._changed()

    def _on_input_marker(self, key: str, level: float) -> None:
        if key == "gamma":
            gamma = gamma_for_marker(self._value("in_black"), self._value("in_white"), level)
            # Snapped on the showing numbering's grid, as a typed value is.
            shown = shown_gamma(gamma, self.gamma_numbering)
            self._set("gamma", stored_gamma(shown, self.gamma_numbering))
        else:
            self._set(key, level)
        self._changed()

    def _on_output_marker(self, key: str, level: float) -> None:
        # No crossing rule here: an output black above the white is legal and
        # inverts the channel.
        self._set(key, level)
        self._changed()

    def _on_mode_toggled(self, checked: bool) -> None:
        self._values[BRIGHTNESS_ONLY] = bool(checked)
        self._changed()

    def _on_channel_changed(self, index: int) -> None:
        self._channel = self.channel_combo.itemData(index)
        self._refresh()

    def _restore_defaults(self) -> None:
        for option in self._operation.options_schema():
            self._values[option.name] = option.default
        self._changed()

    def _reset(self, knob: str) -> None:
        """`knob` on the showing channel back to its default, and nothing else.
        A reset that changes nothing still re-shows the fields, replacing any
        uncommitted text, but pushes no preview."""
        name = self._name(knob)
        option = self._operation.find_option(name)
        default = option.clamp(option.default)
        changed = self._values[name] != default
        self._values[name] = default
        if changed:
            self._changed()
        else:
            self._refresh()

    def _auto(self) -> None:
        """Every one of the twenty knobs replaced by Auto Level's, the master
        back at its defaults, so Auto then OK gives exactly the pixels the
        Auto Level command does. Reads the histograms counted at open. The
        brightness-only box is left alone: with the master at its defaults
        it changes nothing."""
        self._values.update(auto_values(self._histograms))
        self._changed()

    def _auto_midtones(self) -> None:
        """`_auto` with each channel's gamma too, so this then OK gives exactly
        the Auto Level and Midtones command's pixels. The gammas are already
        on the stored grid, and the Gamma box only shows them, so neither
        numbering changes what is stored. The master stays at its defaults,
        so the brightness-only box is left alone as in `_auto`."""
        self._values.update(auto_values(self._histograms, midtones=True))
        self._changed()

    def _auto_contrast(self) -> None:
        """Every knob replaced by Auto Contrast's, so this then OK gives exactly
        the command's pixels. Unlike `_auto`, this unticks the brightness-only
        box: Auto Contrast writes the master, which the box would reroute
        through luma, and the command applies it per channel."""
        self._values.update(auto_contrast_values(self._histograms))
        self._values[BRIGHTNESS_ONLY] = False
        self._changed()

    def _apply_preset(self, values: dict) -> None:
        """Set each key a chosen preset holds, leaving the rest as they are,
        except a missing brightness-only key, which is taken as off."""
        # A preset predating the option holds all four channels per-channel.
        values = {BRIGHTNESS_ONLY: False, **values}
        for name, value in values.items():
            self._values[name] = self._operation.find_option(name).clamp(value)
        self._changed()

    def _changed(self) -> None:
        # A pick's report goes stale with any later edit; a disabled row's reason stays.
        if self.pick_buttons["black"].isEnabled():
            self.pick_status.clear()
        self.preset_row.sync(self._values)
        self._refresh()
        self._values_changed()
        self._push_preview()

    # ------------------------------------------------------------------
    # The Effect Brush's settings window (`ui/brush_host.py`)
    # ------------------------------------------------------------------

    def _land_values(self, values: dict) -> None:
        """One update and one refresh, as a pick lands, never `_apply_preset`,
        which reads a missing brightness-only key as off."""
        for name, value in values.items():
            self._values[name] = self._operation.find_option(name).clamp(value)
        self._changed()

    def _renew_counts(self) -> None:
        """Count again after the image moved, so the plots and Auto read it."""
        self._count()
        self._luma_samples = None
        self._refresh()

    def take_inputs(self, extra: dict) -> None:
        """Take a changed Gamma numbering preference: display only."""
        numbering = extra.get("gamma_numbering", self.gamma_numbering)
        if numbering not in GAMMA_NUMBERINGS or numbering == self.gamma_numbering:
            return
        self.gamma_numbering = numbering
        tip = GAMMA_TIPS[numbering]
        self.fields["gamma"].setToolTip(option_tooltip(tip))
        self.fields["gamma"].setStatusTip(tip)
        self._refresh()

    def view_state(self):
        """The channel showing."""
        return self._channel

    def restore_view_state(self, state) -> None:
        index = self.channel_combo.findData(state)
        if index >= 0:
            self.channel_combo.setCurrentIndex(index)

    def values(self) -> dict:
        """The edited values, meaningful only after `exec_()` returns
        Accepted."""
        return dict(self._values)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        """Fields, markers and both histograms, for the showing channel."""
        blocked = self.mode_box.blockSignals(True)
        self.mode_box.setChecked(brightness_only(self._values))
        self.mode_box.blockSignals(blocked)
        for knob, field in self.fields.items():
            if knob == "gamma":
                self._show_gamma(field, self._value(knob))
            else:
                field.show_value(self._value(knob))
        channel = CHANNEL_TITLES[self._channel]
        for knob, button in self.reset_buttons.items():
            option = self._operation.find_option(self._name(knob))
            default = option.clamp(option.default)
            if knob == "gamma":
                # On the box's own grid: the stored one would print "1.0000".
                shown = shown_gamma(default, self.gamma_numbering)
                text = f"{shown:.{SHOWN_GAMMA_DECIMALS}f}"
            else:
                text = format_value(option, default)
            side = "input" if knob in INPUT_KNOBS else "output"
            button.describe(
                f"Reset {channel} {side} {KNOB_TITLES[knob].lower()} to default ({text})"
            )

        in_black, in_white = self._value("in_black"), self._value("in_white")
        self.input_view.set_markers(
            {
                "in_black": (in_black, BLACK_FILL),
                "gamma": (
                    gamma_marker_level(in_black, in_white, self._value("gamma")),
                    GAMMA_FILL,
                ),
                "in_white": (in_white, WHITE_FILL),
            }
        )
        self.output_view.set_markers(
            {
                "out_black": (self._value("out_black"), BLACK_FILL),
                "out_white": (self._value("out_white"), WHITE_FILL),
            }
        )

        final = luts_from_values(self._values)
        tint = CHANNEL_TINTS[self._channel]
        if self._channel == "rgb" and brightness_only(self._values):
            source, result = self._luma_histograms()
        elif self._channel == "rgb":
            # The master's input is what the three channel tables produced.
            channel_only = channel_luts(self._values)
            source = sum(
                mapped_histogram(self._histograms[c], channel_only[c]) for c in range(3)
            )
            result = sum(mapped_histogram(self._histograms[c], final[c]) for c in range(3))
        else:
            c = CHANNELS.index(self._channel) - 1
            source = self._histograms[c]
            if brightness_only(self._values):
                # The master scales channels together, so no table gives channel c.
                result = self._sampled_counts(lambda rgb: levels_transform(self._values)(rgb)[:, c])
            else:
                result = mapped_histogram(self._histograms[c], final[c])
        self.input_view.set_histogram(source, tint)
        self.output_view.set_histogram(result, tint)

    def _luma_histograms(self) -> tuple[np.ndarray, np.ndarray]:
        """Brightness mode's input and output plots: the luma of the unique
        samples after the channel tables, then after the whole transform."""
        tables = channel_luts(self._values)
        transform = levels_transform(self._values)

        def channel_mapped(rgb):
            return np.stack([tables[c][rgb[:, c]] for c in range(3)], axis=-1)

        return (
            self._sampled_counts(lambda rgb: luma_levels(channel_mapped(rgb))),
            self._sampled_counts(lambda rgb: luma_levels(transform(rgb))),
        )

    def _sampled_counts(self, levels_of) -> np.ndarray:
        """A `(256,)` count of `levels_of` over the cached unique samples, each
        counting its summed weight. Takes the samples on first use."""
        if self._luma_samples is None:
            self._luma_samples = self._unique_samples()
        colours, weights = self._luma_samples
        if len(colours) == 0:
            return np.zeros(256, dtype=np.int64)
        levels = np.asarray(levels_of(colours)).astype(np.intp)
        tally = np.bincount(levels, weights=weights, minlength=256)[:256]
        return np.rint(tally).astype(np.int64)

    def _unique_samples(self) -> tuple[np.ndarray, np.ndarray]:
        if self._document is None:
            return np.zeros((0, 3), dtype=np.uint8), np.zeros(0)
        samples, weights = plot_samples(self._document, limit=PLOT_SAMPLES)
        colours, inverse = np.unique(samples[:, :3], axis=0, return_inverse=True)
        inverse = inverse.ravel()
        summed = np.bincount(inverse, weights=weights, minlength=len(colours))
        return colours, summed

    def _show_gamma(self, field, stored: float) -> None:
        """`stored` in the showing numbering, with signals blocked around the
        `setDecimals` as well as the `setValue`, since the first re-rounds
        and emits the box's current value."""
        blocked = field.blockSignals(True)
        field.setDecimals(shown_gamma_decimals(stored, self.gamma_numbering))
        field.setValue(shown_gamma(stored, self.gamma_numbering))
        field.blockSignals(blocked)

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


__all__ = ["LevelsDialog", "gamma_for_marker", "gamma_marker_level"]
