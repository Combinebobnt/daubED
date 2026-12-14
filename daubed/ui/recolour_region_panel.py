"""Criterion and quick adjustments for the Recolour Wizard's selected region.

The panel edits a Region value, not the document. The wizard owns the list,
step chains, preview and undo; loading a row here must never count as editing it.

**Aim at a Target opens the Aim row in a window of its own**, not inline
under Quick adjust: a mockup with it expanded inline put the wizard at about
900 pixels high, against about 650 without. The panel has no runner, so the wizard supplies what
the row measures and solves (`QuickAimHooks`); the panel only moves its
sliders, as one edit.
"""

from collections.abc import Callable
from dataclasses import astuple, dataclass, replace
from functools import partial

from PyQt5.QtCore import QRect, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from daubed.core import colour_words
from daubed.core.palette_ops import DEFAULT_RANGE_BOUNDS, BandBounds, HueRangeBounds
from daubed.core.recolour_regions import (
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    MAX_INDEX,
    Region,
)
from daubed.ops import OPERATIONS
from daubed.ui import modal_pick
from daubed.ui.aim_row import AimRow
from daubed.ui.hue_range_bar import BandRangeBar, HueRangeBar, banded_spectrum
from daubed.ui.option_fields import (
    OptionSpinBox,
    ValueResetButton,
    align_unit_labels,
    field_for_option,
    format_value,
    option_row,
)


class _PaletteRun(QWidget):
    """32 entries per row; outline each row's part of the inclusive run."""

    columns = 32
    cell = 11

    def __init__(self, palette):
        super().__init__()
        self.entries = palette.entries
        self.first, self.last = 0, len(self.entries) - 1
        rows = (len(self.entries) + self.columns - 1) // self.columns
        self.setFixedSize(QSize(self.columns * self.cell + 3, rows * self.cell + 3))

    def set_run(self, first, last):
        self.first, self.last = first, last
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        for i, (r, g, b, a) in enumerate(self.entries):
            row, col = divmod(i, self.columns)
            colour = QColor(int(r), int(g), int(b)) if a else QColor(200, 200, 200)
            painter.fillRect(1 + col * self.cell, 1 + row * self.cell, self.cell, self.cell, colour)
        painter.setPen(QPen(self.palette().color(self.foregroundRole()), 2))
        start = self.first
        last = min(self.last, len(self.entries) - 1)
        while start <= last:
            row, col = divmod(start, self.columns)
            count = min(self.columns - col, last - start + 1)
            painter.drawRect(QRect(
                1 + col * self.cell, 1 + row * self.cell, count * self.cell + 1, self.cell + 1
            ))
            start += count


PICK_BAND_TIP = "Click a colour on the canvas to set the range around it. Esc cancels."
PICK_FITS_TIP = (
    "Click a colour on the canvas: the range takes in that colour's group in this "
    "image (its dark reds, say) and stops short of the colours around it. Esc cancels."
)

AIM_BUTTON_TEXT = "A&im at a Target..."
AIM_BUTTON_TIP = (
    "Choose the hue, saturation or lightness this region should end up with, "
    "and set Hue, Saturation and Lightness above to get it there."
)
AIM_WINDOW_TITLE = "Aim Quick Adjust"
#: The Aim row's own words say "the sliders above", which this window has none of.
AIM_WINDOW_GUIDE = "Press Aim: Quick adjust's sliders move so the ticked figures land there."
AIM_WINDOW_AIM_TIP = (
    "Move Quick adjust's Hue, Saturation and Lightness so the ticked figures land "
    "on their targets, as one edit. You can still adjust them before OK."
)


@dataclass(frozen=True)
class QuickAimHooks:
    """What the Aim row needs from the wizard: `now(kind)` and `aim(target)`
    as `AimRow` takes them, the region's name, a note true of every reading
    (or ""), and `closed()` once the window goes."""

    now: Callable
    aim: Callable
    region_name: Callable
    standing_note: Callable = lambda: ""
    closed: Callable = lambda: None


class RegionPanel(QWidget):
    regionChanged = pyqtSignal(object)
    #: The `(r, g, b)` Pick from Image just set the range from.
    picked = pyqtSignal(object)

    def __init__(self, document, pick, parent=None, *, aim=None, samples=None):
        super().__init__(parent)
        #: The raw sampler, for the Aim row's own pick.
        self._pick = pick
        self._aim_hooks = aim
        #: Returns the image's `target_solve.Samples` for Pick from Image to fit
        #: the picked colour's group to; without it the pick sets a fixed band.
        self._samples = samples
        #: The open Aim window, while there is one.
        self.aim_dialog = None
        self._picker = modal_pick.ModalColourPick(self, self._picked, pick)
        self.pages = QStackedWidget()
        self._pages = {
            KIND_COLOUR: self._colour_page(),
            KIND_INDICES: self._indices_page(document.palette),
            KIND_REST: self._note_page(
                "Everything the Colour range and Palette indices regions leave: where "
                "they reach a colour only partly, this region takes the rest of it. "
                "Nothing to set."
            ),
            KIND_WHOLE: self._note_page(
                "Every pixel, the transparent ones included. A recipe with only this "
                "region is a plain chain of steps, as the wizard was before regions."
            ),
        }
        for page in self._pages.values():
            self.pages.addWidget(page)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pages)
        layout.addWidget(self._quick_box())
        self.set_region(Region(KIND_WHOLE))

    @staticmethod
    def _page():
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        return page, layout

    def _note_page(self, text):
        page, layout = self._page()
        label = QLabel(text)
        label.setWordWrap(True)
        layout.addWidget(label)
        layout.addStretch()
        return page

    def _colour_page(self):
        page, layout = self._page()
        self.any_hue = QCheckBox("Any &hue")
        self.any_hue.clicked.connect(self._toggle_hue)
        self.pick_button = QPushButton("Pic&k from Image")
        self.pick_button.setAutoDefault(False)
        reason = self._picker.unavailable_reason
        self.pick_button.setEnabled(not reason)
        self.pick_button.setToolTip(
            reason or (PICK_FITS_TIP if self._samples is not None else PICK_BAND_TIP)
        )
        self.pick_button.clicked.connect(self._start_pick)
        row = QHBoxLayout()
        row.addWidget(self.any_hue)
        row.addStretch()
        row.addWidget(self.pick_button)
        layout.addLayout(row)
        self.hue_bar = HueRangeBar()
        self.hue_bar.bounds_dragged.connect(lambda *bounds: self._edit(hue=HueRangeBounds(*bounds)))
        layout.addWidget(self.hue_bar)
        form = QFormLayout()
        form.setVerticalSpacing(3)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.band_bars = {}
        for key in ("saturation", "lightness"):
            bar = BandRangeBar(key)
            bar.bounds_dragged.connect(lambda *b, key=key: self._edit(**{key: BandBounds(*b)}))
            form.addRow(key.capitalize(), bar)
            self.band_bars[key] = bar
        layout.addLayout(form)
        self.readout = QLabel()
        self.readout.setWordWrap(True)
        self.readout.setFixedHeight(3 * self.readout.fontMetrics().lineSpacing() + 2)
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout.addWidget(self.readout)
        return page

    def _indices_page(self, palette):
        page, layout = self._page()
        row = QHBoxLayout()
        self.first_index, self.last_index = OptionSpinBox(), OptionSpinBox()
        for label, box in (("&First index", self.first_index), ("&Last index", self.last_index)):
            caption = QLabel(label)
            caption.setBuddy(box)
            box.setRange(0, MAX_INDEX)
            box.setKeyboardTracking(False)
            row.addWidget(caption)
            row.addWidget(box)
        self.first_index.valueChanged.connect(
            lambda v: self._edit(first_index=v, last_index=max(v, self._region.last_index))
        )
        self.last_index.valueChanged.connect(
            lambda v: self._edit(first_index=min(v, self._region.first_index), last_index=v)
        )
        row.addStretch()
        layout.addLayout(row)
        self.strip = None if palette is None else _PaletteRun(palette)
        if self.strip is not None:
            layout.addWidget(self.strip)
        self.index_readout = QLabel()
        self.index_readout.setWordWrap(True)
        layout.addWidget(self.index_readout)
        layout.addStretch()
        return page

    def _quick_box(self):
        box = QGroupBox("Quick adjust")
        form = QFormLayout(box)
        form.setVerticalSpacing(3)
        self.fields, self.reset_buttons = {}, {}
        for operation, keys in (
            ("hue_saturation", ("hue", "saturation", "lightness")),
            ("brightness_contrast", ("brightness", "contrast")),
        ):
            op = OPERATIONS[operation]()
            for key in keys:
                opt = op.find_option(key)
                field = field_for_option(
                    opt, opt.default, partial(self._quick_edit, key),
                    allow_slider=True, unit_beside=True,
                )
                field.setToolTip(opt.tip)
                button = ValueResetButton(partial(self._quick_edit, key, opt.default))
                title = key.capitalize()
                button.describe(f"Reset {title} to default ({format_value(opt, opt.default)})")
                form.addRow(title, option_row(field, opt, button))
                self.fields[key], self.reset_buttons[key] = field, button
        align_unit_labels(field.unit_label for field in self.fields.values())
        self.aim_button = None
        if self._aim_hooks is not None:
            self.aim_button = QPushButton(AIM_BUTTON_TEXT)
            self.aim_button.setAutoDefault(False)
            self.aim_button.setToolTip(AIM_BUTTON_TIP)
            self.aim_button.clicked.connect(self.open_aim)
            row = QHBoxLayout()
            row.addStretch()
            row.addWidget(self.aim_button)
            form.addRow(row)
        return box

    def make_aim_dialog(self) -> QDialog:
        """The Aim window, built but not shown."""
        hooks = self._aim_hooks
        dialog = QDialog(self)
        dialog.setWindowTitle(AIM_WINDOW_TITLE)
        dialog.aim_row = AimRow(
            hooks.now, hooks.aim, pick=self._pick, region_name=hooks.region_name,
            standing_note=hooks.standing_note(), aim_tip=AIM_WINDOW_AIM_TIP,
            guide_aim=AIM_WINDOW_GUIDE, collapsible=False,
        )
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(dialog.aim_row)
        layout.addWidget(buttons)
        return dialog

    def open_aim(self) -> None:
        """Show the Aim window over the wizard until it is closed."""
        # Building it measures the region, which can take a second on a large layer.
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.aim_dialog = self.make_aim_dialog()
        finally:
            QApplication.restoreOverrideCursor()
        try:
            self.aim_dialog.exec_()
        finally:
            self.aim_dialog.deleteLater()
            self.aim_dialog = None
            self._aim_hooks.closed()

    def refresh_aim(self) -> None:
        """Re-measure in the open Aim window, if there is one."""
        if self.aim_dialog is not None:
            self.aim_dialog.aim_row.refresh()

    def set_quick(self, values: dict) -> None:
        """Move the named Quick adjust sliders to `values` as one edit."""
        for key, value in values.items():
            self.fields[key].show_value(value)
        self._edit(quick=replace(self._region.quick, **values))

    def set_region(self, region: Region) -> None:
        """Load an external value without emitting, even when switching pages."""
        self._picker.cancel()
        self._region = region
        self.pages.setCurrentWidget(self._pages[region.kind])
        if region.kind == KIND_COLOUR:
            self._show_colour(region.hue or DEFAULT_RANGE_BOUNDS["reds"])
        elif region.kind == KIND_INDICES:
            self._show_indices()
        for key, field in self.fields.items():
            field.show_value(getattr(region.quick, key))

    def _edit(self, **changes):
        region = replace(self._region, **changes)
        if region != self._region:
            self._region = region
            if region.kind == KIND_COLOUR and "quick" not in changes:
                self._show_colour(region.hue or HueRangeBounds(*self.hue_bar.bounds()))
            elif region.kind == KIND_INDICES and "quick" not in changes:
                self._show_indices()
            self.regionChanged.emit(region)

    def _quick_edit(self, key, value):
        self.fields[key].show_value(value)
        self._edit(quick=replace(self._region.quick, **{key: value}))

    def _show_indices(self):
        first, last = self._region.first_index, self._region.last_index
        self.first_index.show_value(first)
        self.last_index.show_value(last)
        if self.strip is None:
            self.index_readout.setText("Palette indices regions need an indexed image.")
            return
        self.strip.set_run(first, last)
        count = max(0, min(last + 1, len(self.strip.entries)) - first)
        entries = "entry" if count == 1 else "entries"
        self.index_readout.setText(f"{count} palette {entries} in range. Indices have no falloff.")

    def _show_colour(self, shown):
        region = self._region
        any_hue = region.hue is None
        self.any_hue.setChecked(any_hue)
        self.hue_bar.setEnabled(not any_hue)
        self.hue_bar.label = region.label
        self.hue_bar.set_bounds(*astuple(shown))
        if not self.hue_bar.is_dragging():
            self.hue_bar.centre_on_range()
        hue = (shown.core_start + shown.core_width / 2) % 360
        middle = QColor.fromHsvF(hue / 360, 1.0, 1.0)
        gradients = {
            "saturation": [(0.0, QColor(128, 128, 128)), (1.0, middle)],
            "lightness": [(0.0, QColor(Qt.black)), (0.5, middle), (1.0, QColor(Qt.white))],
        }
        text = ["Any hue." if any_hue else (
            f"Hue {shown.core_start:g} to {shown.core_end:g} deg, "
            f"falloff {shown.falloff_left:g} and {shown.falloff_right:g}."
        )]
        for key, bar in self.band_bars.items():
            band = getattr(region, key)
            bar.label = region.label
            bar.set_bounds(*astuple(band))
            bar.set_stops(gradients[key])
            low, high = sorted((band.low, band.high))
            words = "any" if band.is_unlimited else f"{low:g} to {high:g} %"
            if low and band.falloff_low:
                words += f", falloff {band.falloff_low:g} below"
            if high < 100 and band.falloff_high:
                words += f", falloff {band.falloff_high:g} above"
            text.append(f"{key.capitalize()} {words}.")
        self.hue_bar.set_spectrum(banded_spectrum(
            self.band_bars["saturation"].bounds()[:2], self.band_bars["lightness"].bounds()[:2]
        ))
        self.readout.setText(" ".join(text))

    def _toggle_hue(self, checked):
        self._edit(hue=None if checked else HueRangeBounds(*self.hue_bar.bounds()))

    def _start_pick(self):
        if not self._picker.start():
            self.readout.setText(modal_pick.GRAB_FAILED)

    def _picked(self, rgba):
        rgb = tuple(int(c) for c in rgba[:3])
        fit = colour_words.fitted(rgb, self._samples()) if self._samples is not None else None
        band = fit.region if fit is not None else colour_words.picked_band(rgb)
        self._edit(hue=band.hue, saturation=band.saturation, lightness=band.lightness)
        self.picked.emit(rgb)
