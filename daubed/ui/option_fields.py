"""Widgets for one option, shared by every surface that renders a schema.

**A free function rather than a strip method**, so a second surface
(`ui/operation_dialog.py`) reaches every field class here the same way
`ToolOptionsStrip` always did, instead of rendering the option itself or
inheriting neither of the two hard-won behaviours below.
`tests/test_settings_dialog.py::test_a_tool_key_still_fires_with_a_tool_option_focused`
and `tests/test_main_window.py::test_a_choice_control_is_wide_enough_for_its_longest_label`
both exercise them only through `ToolOptionsStrip`, which is what makes this
module, not a docstring claim, the thing that keeps a third surface honest.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PyQt5.QtCore import QEvent, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QKeySequence, QPainter, QPalette, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QAction,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    CurveOption,
    FloatOption,
    GradientOption,
    IndexOption,
    IntOption,
    Option,
    PoolOption,
    RemapOption,
    TextOption,
)
from daubed.ui import icons
from daubed.ui.dialog_help import option_tooltip
from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
from daubed.ui.histogram_view import paint_bars
from daubed.ui.icons import DialogIconButton
from daubed.ui.themes import blend


class OptionSpinBox(QSpinBox):
    """A spin box that passes tool keys through but keeps Enter for editing.

    Qt offers the focused widget a `ShortcutOverride` before it consults the
    shortcut map, and every text-entry widget claims unmodified printable keys.
    A plain `QSpinBox` therefore eats the tool keys: measured, with one focused,
    a bare `P` never reached its action - and the failure is silent, because the
    box rejects the letter as input too, so nothing at all appears to happen.
    That reads as a broken shortcut rather than as focus being somewhere else.

    Declining the override for an unmodified letter costs nothing, since a spin
    box has no use for one: its own validator rejects letters. Modified
    sequences are left alone, so the box keeps `Ctrl+A` and the rest of its
    editing keys.

    Return and keypad Enter need the opposite treatment: claim them so the
    value commits without also firing the window's Commit and Deselect action.
    The normal key press still reaches Qt's spin-box editing handler.
    """

    def event(self, event):
        if (
            event.type() == QEvent.ShortcutOverride
            and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
        ):
            event.accept()
            return True
        if (
            event.type() == QEvent.ShortcutOverride
            and event.modifiers() == Qt.NoModifier
            and Qt.Key_A <= event.key() <= Qt.Key_Z
        ):
            event.ignore()
            return True
        return super().event(event)

    def show_value(self, value) -> None:
        """Display `value` without reporting it back as an edit.

        Named the same as `OptionComboBox`'s, so the refresh path has one call
        and no type dispatch, the same trade `ChoiceOption.clamp` makes by
        borrowing `IntOption`'s method name.
        """
        blocked = self.blockSignals(True)
        self.setValue(int(value))
        self.blockSignals(blocked)


class OptionDoubleSpinBox(QDoubleSpinBox):
    """A spin box for a `FloatOption`, carrying `OptionSpinBox`'s fix.

    It needs those fixes for the same reason and to the same degree: a
    `QDoubleSpinBox` is a text-entry widget, so a focused one claims the
    unmodified tool keys and the failure is the same silent nothing-happens.
    Its own validator rejects letters, so declining the override costs it
    nothing. Return and keypad Enter must instead stay with the field to
    apply its value without triggering a window shortcut.
    """

    def event(self, event):
        if (
            event.type() == QEvent.ShortcutOverride
            and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
        ):
            event.accept()
            return True
        if (
            event.type() == QEvent.ShortcutOverride
            and event.modifiers() == Qt.NoModifier
            and Qt.Key_A <= event.key() <= Qt.Key_Z
        ):
            event.ignore()
            return True
        return super().event(event)

    def show_value(self, value) -> None:
        blocked = self.blockSignals(True)
        self.setValue(float(value))
        self.blockSignals(blocked)


class _ChoiceIconDelegate(QStyledItemDelegate):
    """Match the popup's Base or Highlight, not the closed combo's button."""

    def __init__(self, view, choice: ChoiceOption) -> None:
        super().__init__(view)
        self._choice = choice

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        name = self._choice.icon_for(index.data(Qt.UserRole))
        if not name:
            return
        selected = bool(option.state & QStyle.State_Selected)
        group = QPalette.Active if option.state & QStyle.State_Active else QPalette.Inactive
        face = QPalette.Highlight if selected else QPalette.Base
        text = QPalette.HighlightedText if selected else QPalette.Text
        option.icon = icons.provider().surface_icon(
            name, option.palette.color(group, face),
            ink=option.palette.color(group, text), selected=selected,
        )


class OptionComboBox(QComboBox):
    """A combo box for a `ChoiceOption`, carrying the spin box's two fixes.

    **It declines unmodified letters the same way**, and needs to more than the
    spin box did: a non-editable `QComboBox` claims them for its own keyboard
    search, which *does* something visible (it jumps the selection to an item
    starting with that letter), so a focused one would both eat the tool key
    and silently change the option.

    **And it is sized to its widest label, not capped.** A dock is floored by
    the widest thing in it, so one long label there sets the width of the
    whole panel; a toolbar floors nothing, so a cap there only eats the label.
    Measured at a 3-character cap: the combo was 80px against the 85px
    "Contiguous" needs for its text alone, before the arrow and the frame, so
    it rendered as "Contigu".

    A schema-backed combo keeps its original per-value tips so document
    refusals can temporarily replace them. The closed label's icon follows
    the combo's painted face; the popup resolves its own icons on each row.
    """

    def __init__(self, parent=None, *, option: ChoiceOption | None = None) -> None:
        self._choice_option = option
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        if option is not None and option.icons:
            # The menu delegate reserves menu margins as well as the icon,
            # eliding labels that fit the combo itself. Paint standard list rows.
            view = self.view()
            # Qt owns the C++ delegate, but the Python overrides need a live wrapper.
            self._choice_delegate = _ChoiceIconDelegate(view, option)
            view.setItemDelegate(self._choice_delegate)
            view.setIconSize(self.iconSize())

    def _refresh_choice_icons(self) -> None:
        choice = self._choice_option
        if choice is None or not choice.icons or not self.count():
            return
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        palette = option.palette
        group = QPalette.Active if self.isActiveWindow() else QPalette.Inactive
        palette.setCurrentColorGroup(group)
        option.palette = palette
        # Sample the enabled control under the label icon. Fusion shades it away from Button.
        option.state |= QStyle.State_Enabled
        style = self.style()
        field = style.subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self)
        inset = min(field.width() // 2, 2 + option.iconSize.width() // 2)
        x = field.right() - inset if option.direction == Qt.RightToLeft else field.left() + inset
        pixel = QImage(1, 1, QImage.Format_RGB32)
        pixel.fill(palette.color(QPalette.Button))
        painter = QPainter(pixel)
        painter.translate(-x, -field.center().y())
        style.drawComplexControl(QStyle.CC_ComboBox, option, painter, self)
        painter.end()
        face = pixel.pixelColor(0, 0)
        ink = palette.color(QPalette.ButtonText)
        for index in range(self.count()):
            name = choice.icon_for(self.itemData(index))
            if name:
                icon = icons.provider().surface_icon(name, face, ink=ink)
                if icon.cacheKey() != self.itemIcon(index).cacheKey():
                    self.setItemIcon(index, icon)

    def event(self, event):
        if (
            event.type() == QEvent.ShortcutOverride
            and event.modifiers() == Qt.NoModifier
            and Qt.Key_A <= event.key() <= Qt.Key_Z
        ):
            event.ignore()
            return True
        handled = super().event(event)
        if event.type() in (
            QEvent.PaletteChange,
            QEvent.StyleChange,
            QEvent.WindowActivate,
            QEvent.WindowDeactivate,
            QEvent.Show,
            QEvent.Resize,
            QEvent.HoverEnter,
            QEvent.HoverLeave,
        ):
            self._refresh_choice_icons()
        return handled

    def showPopup(self) -> None:
        view = self.view()
        # Install after creating Qt's popup so our filter sees releases first.
        view.installEventFilter(self)
        view.viewport().installEventFilter(self)
        super().showPopup()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.MouseButtonRelease:
            view = self.view()
            viewport = view.viewport()
            if view.isVisible() and (watched is view or watched is viewport):
                point = viewport.mapFromGlobal(event.globalPos())
                if viewport.rect().contains(point):
                    hit = view.indexAt(point)
                    # Qt commits the highlighted row, which can still be the
                    # previous enabled row when the pointer is over a disabled one.
                    if hit.isValid() and not hit.flags() & Qt.ItemIsEnabled:
                        return True
        return super().eventFilter(watched, event)

    def show_value(self, value) -> None:
        index = self.findData(value)
        if index < 0:
            return
        blocked = self.blockSignals(True)
        self.setCurrentIndex(index)
        self.blockSignals(blocked)

    def disable_choice(self, choice: str, reason: str) -> None:
        """Grey one entry, with `reason` as that entry's own tooltip.

        The entry stays on the list, as `OptionCurveField.disable_choice` keeps
        its mode, so the choice can be seen to exist and the reason read. A
        disabled entry that is already current stays shown: which value the
        combo displays is `show_value`'s business, not this method's.
        """
        index = self.findData(choice)
        if index < 0:
            return
        item = self.model().item(index)
        if item is not None:
            item.setEnabled(False)
            item.setToolTip(reason)

    def set_disabled_choices(self, pairs: tuple[tuple[str, str], ...]) -> None:
        """Make exactly `pairs` the greyed entries, re-enabling every other.

        **The re-enable pass is the point.** The tool strip keeps its widgets
        across a document switch, so a disable-only call would leave one
        document's refusals greyed on the next document that has none.
        """
        model = self.model()
        option = self._choice_option
        for index in range(self.count()):
            item = model.item(index)
            if item is not None:
                item.setEnabled(True)
                item.setToolTip(option.tip_for(self.itemData(index)) if option else "")
        for choice, reason in pairs:
            self.disable_choice(choice, reason)


class OptionCheckBox(QCheckBox):
    """A checkbox for a `BoolOption`.

    Needs neither of the spin box's and combo box's `ShortcutOverride` fixes:
    a checkbox is not a text-entry widget and claims no unmodified letter for
    itself, so a bare tool key reaching it is left alone rather than eaten.
    """

    def show_value(self, value) -> None:
        """Display `value` without reporting it back as an edit.

        Named the same as the other fields' method, for the reason
        `field_for_option`'s dispatch exists: one call, no type check.
        """
        blocked = self.blockSignals(True)
        self.setChecked(bool(value))
        self.blockSignals(blocked)


class OptionColourButton(QPushButton):
    """A button for a `ColourOption`: its face is the current colour, and a
    click opens `QColorDialog` on it.

    Emits `colour_changed` with a plain `(r, g, b, a)` tuple rather than a
    `QColor`, so the caller, and `core.options.ColourOption.clamp`, never
    need to know Qt exists to make sense of the stored value.

    **Greyed by hand while disabled.** Its face is a stylesheet background,
    and a stylesheet background overrides the disabled palette entirely, so
    a disabled swatch would look exactly as live. `changeEvent` drops the
    fill to `palette(window)` instead, and puts the colour back on re-enable.
    """

    colour_changed = pyqtSignal(tuple)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._value: tuple[int, int, int, int] = (0, 0, 0, 255)
        #: Set while `_restyle` runs: `setStyleSheet` delivers a fresh
        #: `PaletteChange`, which would otherwise restyle again without bound.
        self._restyling = False
        self.clicked.connect(self._choose)

    def show_value(self, value) -> None:
        self._value = (
            int(value[0]),
            int(value[1]),
            int(value[2]),
            int(value[3]),
        )
        self._apply_style()

    def changeEvent(self, event) -> None:
        if event.type() in (QEvent.EnabledChange, QEvent.PaletteChange):
            self._apply_style()
        super().changeEvent(event)

    def _apply_style(self) -> None:
        """`_restyle`, unless it is already running further up the stack."""
        if self._restyling:
            return
        self._restyling = True
        try:
            self._restyle()
        finally:
            self._restyling = False

    def _restyle(self) -> None:
        """Style the button's own face, not the widget tree under it.

        **Scoped to `QPushButton`, not a bare property list.** Qt Style
        Sheets cascade an unscoped `background-color` down to descendant
        widgets that don't set their own, and a dialog parented under this
        button would count as one, so a bare rule would leak this swatch's
        colour into it. A type-selector rule applies only to matching
        widgets, not their children.

        Disabled, the face is the window colour and the text keeps the
        palette's own disabled ink, so it reads as greyed in every theme.
        """
        red, green, blue, alpha = self._value
        self.setText(f"{red:02X}{green:02X}{blue:02X}{alpha:02X}")
        if self.isEnabled():
            readable = "#000000" if QColor(red, green, blue).lightnessF() > 0.5 else "#ffffff"
            css = (
                f"QPushButton {{ background-color: rgba({red}, {green}, {blue}, "
                f"{alpha / 255:.3f}); color: {readable}; }}"
            )
        else:
            css = "QPushButton { background-color: palette(window); }"
        self.setStyleSheet(css)

    def picker_parent(self) -> QWidget:
        """The window the colour picker belongs to: this button's, unless
        that is a popup, such as the options strip's group menu.

        A popup closes the moment a dialog shows (measured under offscreen
        with the real picker), so a picker parented to one would hang off a
        hidden window. The popup's own owner is the window
        the user is working in, and the picker is stacked over that instead.
        """
        window = self.window()
        while window.windowType() == Qt.Popup and window.parentWidget() is not None:
            window = window.parentWidget().window()
        return window

    def _choose(self) -> None:
        red, green, blue, alpha = self._value
        current = QColor(red, green, blue, alpha)
        # Parented to a window, not to this button: the button carries its
        # own stylesheet, and a dialog under it would be inside its cascade.
        chosen = QColorDialog.getColor(
            current, self.picker_parent(), "Colour", QColorDialog.ShowAlphaChannel
        )
        if chosen.isValid():
            self.show_value((chosen.red(), chosen.green(), chosen.blue(), chosen.alpha()))
            self.colour_changed.emit(self._value)


class OptionSliderField(QWidget):
    """A spin box with a slider beside it, for a bounded `IntOption` that
    opts in via `slider=True`.

    Plain arguments rather than an `Option`, because Recolour Entries has no
    schema to hand it; `_slider_for` below is the thin adapter, matching
    `_spin_for`. Both halves are public (`.spin`, `.slider`) so a caller or a
    test can drive either one directly, the way `colours_panel` already
    exposes its own `.sliders`.

    **Three wiring paths, each writing only into the half that did not
    fire**, so one user edit produces exactly one `valueChanged(int)`
    whichever half was touched, and `show_value` produces none:

    - `slider.valueChanged` calls `spin.show_value(v)` (blocked, so it does
      not re-emit), then emits this widget's own `valueChanged`.
    - `spin.valueChanged` sets the slider under `blockSignals`, then emits.
    - `show_value(v)` sets both under `blockSignals` and emits nothing.

    Mirroring either path with a plain `setValue` instead of `show_value`
    either double-reports (the other half's own `valueChanged` fires and
    re-enters this same wiring) or, done carelessly enough, recurses.

    `spin.setKeyboardTracking(False)` is set here, not on the plain
    `OptionSpinBox` path: with a bar attached, typing `-180` with tracking on
    emits at `-1`, `-18` and `-180` in turn, and the slider visibly jumps
    toward a value the user has not finished typing. It does not affect a
    programmatic `setValue`.

    `_make_spin`, `_ticks` and `_from_ticks` are the seam
    `OptionFloatSliderField` overrides: the slider always counts integer
    ticks, and only the mapping between a tick and a value differs.
    """

    valueChanged = pyqtSignal(int)

    def __init__(
        self, minimum, maximum, suffix="", gradient="", parent=None, *, unit=None
    ) -> None:
        super().__init__(parent)
        self.spin = self._make_spin(minimum, maximum)
        if suffix:
            self.spin.setSuffix(suffix)
        #: The unit drawn after the spin box (`unit=`, "" for an empty one
        #: that only holds the column), or None when the unit is in the box.
        #: A child of this field, so it greys with it for free.
        self.unit_label = None if unit is None else UnitLabel(unit)
        self.spin.setKeyboardTracking(False)
        self.spin.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(self._ticks(minimum), self._ticks(maximum))
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.slider.setMinimumWidth(120)

        #: The `GRADIENT_NAMES` entry this groove paints, or "" for none, so
        #: a dialog can tell which fields carry a live bar to recompute.
        self.gradient_name = gradient
        # Stashed so `changeEvent` can drop it and put it back, rather than
        # recomputing the ramp on every enable/disable.
        self._gradient_css = (
            slider_gradient_css(ramp_stops(gradient, minimum, maximum)) if gradient else ""
        )
        if self._gradient_css:
            self.slider.setStyleSheet(self._gradient_css)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider)
        layout.addWidget(self.spin)
        if self.unit_label is not None:
            layout.addWidget(self.unit_label)

        self.slider.valueChanged.connect(self._slider_edited)
        self.spin.valueChanged.connect(self._spin_edited)

    def _make_spin(self, minimum, maximum) -> QSpinBox | QDoubleSpinBox:
        spin = OptionSpinBox()
        spin.setRange(minimum, maximum)
        return spin

    def _ticks(self, value) -> int:
        return int(value)

    def _from_ticks(self, ticks: int):
        return ticks

    def _slider_edited(self, ticks: int) -> None:
        value = self._from_ticks(ticks)
        self.spin.show_value(value)
        self.valueChanged.emit(value)

    def _spin_edited(self, value) -> None:
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(self._ticks(value))
        self.slider.blockSignals(blocked)
        self.valueChanged.emit(value)

    def value(self) -> int:
        return self.spin.value()

    def setValue(self, value) -> None:
        """Delegates to `.spin`, so it emits (matching `QSpinBox`) through
        the wiring above. Load-bearing, not convenience: existing call sites
        drive `dialog._hue.setValue(90)` against what used to be a bare spin
        box, and this keeps them green with no edit."""
        self.spin.setValue(value)

    def show_value(self, value) -> None:
        """Display `value` on both halves without reporting it back as an
        edit. Named and blocked the same way `OptionSpinBox.show_value` is,
        so a refresh path has one call regardless of which field it hits."""
        blocked_spin = self.spin.blockSignals(True)
        blocked_slider = self.slider.blockSignals(True)
        self.spin.show_value(value)
        self.slider.setValue(self._ticks(self.spin.value()))
        self.spin.blockSignals(blocked_spin)
        self.slider.blockSignals(blocked_slider)

    def set_gradient(self, stops) -> None:
        """Repaint the groove as `stops`, for a bar that follows other values.

        An identical ramp restyles nothing, so a recompute on every edit
        costs no repaint when the bar did not change. While disabled the
        new CSS is only stored: the groove must stay native grey, and
        `changeEvent` puts the stored, current CSS back on re-enable.
        """
        css = slider_gradient_css(stops)
        if css == self._gradient_css:
            return
        self._gradient_css = css
        if self.isEnabled():
            self.slider.setStyleSheet(css)

    def setToolTip(self, text: str) -> None:
        """Forwarded to every child, not just recorded on the container.

        `field_for_option`'s unbuilt path calls `setToolTip`/`setStatusTip`
        on whatever it built, and the obvious `assert field.toolTip() ==
        "..."` reads the container's own property straight back, which
        passes whether or not a user hovering the spin box or slider sees
        anything at all. Overriding the setter, not the getter, keeps that
        existing assertion true while making the tip actually reach both
        children.
        """
        super().setToolTip(text)
        self.spin.setToolTip(text)
        self.slider.setToolTip(text)
        if self.unit_label is not None:
            self.unit_label.setToolTip(text)

    def setStatusTip(self, text: str) -> None:
        super().setStatusTip(text)
        self.spin.setStatusTip(text)
        self.slider.setStatusTip(text)
        if self.unit_label is not None:
            self.unit_label.setStatusTip(text)

    def changeEvent(self, event) -> None:
        """Drop the gradient stylesheet while disabled, restore it when
        re-enabled.

        A stylesheet background overrides the disabled palette entirely,
        silently: a gradient groove is exactly that shape, so a disabled
        slider would otherwise keep painting its full-colour gradient.
        Clearing to `""` restores the native Fusion groove, which greys
        correctly on its own.

        **Matches `QEvent.EnabledChange` only, not `PaletteChange`.** A
        `QSlider`'s stylesheet already repaints itself on a theme switch (the
        measurement behind `tests/test_colours_panel.py`'s disabled-swatch
        theme-switch test), so no palette handler is needed here. Avoid one:
        calling `setStyleSheet` from inside a widget's own `PaletteChange`
        handler re-delivers another `PaletteChange` to that same widget even
        when the new stylesheet text is unchanged, which recurses without
        bound into a `RecursionError` that aborts the process rather than a
        hang.
        """
        if event.type() == QEvent.EnabledChange:
            self.slider.setStyleSheet(self._gradient_css if self.isEnabled() else "")
        super().changeEvent(event)


class OptionFloatSliderField(OptionSliderField):
    """`OptionSliderField` for a `FloatOption`: one slider tick per step of
    the option's `decimals` grid, mapped linearly, so a drag lands only on
    values the spin box can show. No gradient: no float option has a ramp.

    Arrow keys on the slider move by the option's `single_step`, and Page
    Up/Down by ten of them, matching what the box's own arrows do.
    """

    valueChanged = pyqtSignal(float)

    def __init__(
        self, minimum, maximum, decimals, step, suffix="", parent=None, *, unit=None
    ) -> None:
        # Read by `_make_spin` and `_ticks`, which the base constructor calls.
        self._decimals = decimals
        self._scale = 10**decimals
        self._step = step
        super().__init__(minimum, maximum, suffix, "", parent, unit=unit)
        tick_step = max(1, round(step * self._scale))
        self.slider.setSingleStep(tick_step)
        self.slider.setPageStep(tick_step * 10)

    def _make_spin(self, minimum, maximum) -> OptionDoubleSpinBox:
        spin = OptionDoubleSpinBox()
        spin.setDecimals(self._decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(self._step)
        return spin

    def _ticks(self, value) -> int:
        return round(float(value) * self._scale)

    def _from_ticks(self, ticks: int) -> float:
        return round(ticks / self._scale, self._decimals)


#: The option types a per-control reset button sits beside: one number each,
#: with a slider or without. A choice, a tick box or a compound editor has no
#: such button, since each is either edited directly or has resets of its own.
RESETTABLE_NUMBERS = (IntOption, FloatOption, IndexOption)

#: The icon a reset button wears, at the size of the main toolbar's.
RESET_ICON = "value-reset"
RESET_ICON_SIZE = 16

#: The gap between a field and its reset button.
RESET_ROW_SPACING = 2


def has_value_reset(option) -> bool:
    """Whether a dialog gives `option`'s field a reset button: a built number.
    An unbuilt one has no wired field for the button to reset."""
    return option.is_built and isinstance(option, RESETTABLE_NUMBERS)


def format_value(option, value) -> str:
    """`value` as `option`'s field shows it: its declared decimals for a
    fraction, then its unit suffix."""
    if isinstance(option, FloatOption):
        text = f"{float(value):.{option.decimals}f}"
    else:
        text = str(int(value))
    return text + getattr(option, "suffix", "")


class ValueResetButton(DialogIconButton):
    """A compact, icon-only button that puts one field back to its default.

    **Reached by Tab, never focused by a click.** A click that took focus would
    first move it out of the spin box beside it, which commits any text typed
    there as an ordinary edit before the reset lands; keeping the focus where
    it is lets the reset replace that pending text instead.

    **Return and keypad Enter press it**, rather than reaching the dialog,
    whose default button would accept it. Claimed at `ShortcutOverride` too,
    the way the spin boxes claim them, so no window action fires either.

    The caller owns the words: `describe` sets the accessible name, tooltip
    and status tip together, with a disabled field's reason added to the tips.
    The tooltip is escaped like the field's own, so markup in an addon label
    shows as written rather than rendering.
    """

    def __init__(self, on_reset: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setIconSize(QSize(RESET_ICON_SIZE, RESET_ICON_SIZE))
        self.set_icon_name(RESET_ICON)
        self.clicked.connect(lambda _checked=False: on_reset())

    def describe(self, description: str, refusal: str = "") -> None:
        """Name the button for what it resets, adding `refusal` (why its field
        is greyed) to the tips while there is one."""
        tip = f"{description}. {refusal}" if refusal else description
        self.setAccessibleName(description)
        self.setToolTip(option_tooltip(tip))
        self.setStatusTip(tip)

    @staticmethod
    def _is_enter(event) -> bool:
        return event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier) and event.key() in (
            Qt.Key_Return,
            Qt.Key_Enter,
        )

    def event(self, event):
        if event.type() == QEvent.ShortcutOverride and self._is_enter(event):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if self._is_enter(event):
            event.accept()
            if not event.isAutoRepeat():
                self.click()
            return
        super().keyPressEvent(event)


class UnitLabel(QLabel):
    """A number's unit ("deg", "%"), drawn beside its box rather than in it.

    `follow(widget)` greys it with a widget that is not its parent, and carries
    that widget's tips: a bare spin box's row holds the label, but
    `option_state` greys and re-tips the field alone. The current state is
    copied on install, since an unbuilt field is already disabled and tipped
    by the time any row exists.
    """

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self._followed: QWidget | None = None

    def follow(self, widget: QWidget) -> None:
        self._followed = widget
        widget.installEventFilter(self)
        self.setEnabled(widget.isEnabled())
        self._copy_tips(widget)

    def _copy_tips(self, widget: QWidget) -> None:
        self.setToolTip(widget.toolTip())
        self.setStatusTip(widget.statusTip())

    def eventFilter(self, watched, event) -> bool:
        if watched is self._followed:
            if event.type() == QEvent.EnabledChange:
                self.setEnabled(watched.isEnabled())
            elif event.type() == QEvent.ToolTipChange:
                self.setToolTip(watched.toolTip())
        return False

    def event(self, event):
        # Callers set the status tip after the tooltip, so no change event
        # sees it current; Qt reads it on Enter, ahead of `enterEvent`.
        if event.type() == QEvent.Enter and self._followed is not None:
            self._copy_tips(self._followed)
        return super().event(event)


class ValueResetRow(QWidget):
    """A field with its reset button after it, as one row's field.

    The field keeps its identity and focus: its focus proxy is the field, so
    a form label's buddy and Tab order still land on the input first. With no
    `unit=` the field keeps its size policy too, and the row takes it as its
    own.

    **With `unit=` (a string, "" included) the row draws the unit itself**,
    for a bare number box with no container of its own: `[box][unit] stretch
    [button]`, the box held at its hint width so the unit hugs the number and
    the button keeps the right-edge column every row shares. `button` may be
    None there, for an unbuilt number that has a unit but nothing to reset.
    """

    def __init__(
        self, field: QWidget, button: ValueResetButton | None = None, parent=None, *, unit=None
    ) -> None:
        super().__init__(parent)
        self.field = field
        self.button = button
        self.unit_label = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(RESET_ROW_SPACING)
        layout.addWidget(field)
        if unit is None:
            self.setSizePolicy(field.sizePolicy())
        else:
            field.setSizePolicy(QSizePolicy.Fixed, field.sizePolicy().verticalPolicy())
            self.unit_label = UnitLabel(unit)
            self.unit_label.follow(field)
            layout.addWidget(self.unit_label)
            layout.addStretch(1)
            self.setSizePolicy(QSizePolicy.Preferred, field.sizePolicy().verticalPolicy())
        if button is not None:
            layout.addWidget(button)
        self.setFocusProxy(field)


def option_row(field: QWidget, option, button: ValueResetButton | None = None) -> QWidget:
    """The widget a dialog puts in `option`'s row, for a field built with
    `unit_beside=True`: a `ValueResetRow` carrying the unit for a bare number
    box (unitless ones too, so every bare number row lays out alike), a plain
    reset row for anything else with a button, else `field` itself.

    A slider field already holds its unit, so it never gets a second one."""
    if isinstance(option, RESETTABLE_NUMBERS) and not isinstance(field, OptionSliderField):
        return ValueResetRow(field, button, unit=getattr(option, "suffix", "").strip())
    if button is not None:
        return ValueResetRow(field, button)
    return field


def align_unit_labels(labels) -> None:
    """Give every unit label in one dialog the widest one's width, so the
    boxes before them keep a shared right edge. Call once the rows exist."""
    labels = list(labels)
    width = max((label.sizeHint().width() for label in labels), default=0)
    for label in labels:
        label.setMinimumWidth(width)


#: Tint per RGB channel, shared by the curve editor's ghost lines and the
#: Levels histogram bars so one channel reads as one colour everywhere.
RGB_TINTS = {
    "red": QColor(200, 40, 40),
    "green": QColor(40, 160, 40),
    "blue": QColor(40, 80, 210),
}

#: The curve editor's R+G+B entry: a view that edits three stored curves at
#: once, never a key in the value's `channels`.
LINKED_CHANNEL = "linked"
LINKED_MEMBERS = ("red", "green", "blue")

#: The channel name last on show in any curve editor this session, so the
#: next one opens where the user left off. Deliberately not persisted, and
#: kept out of the option value so stored settings and macros do not change.
_last_channel: str | None = None


def reset_remembered_channel() -> None:
    """Forget the remembered channel, for test isolation."""
    global _last_channel
    _last_channel = None


def _linked_note(differing) -> str:
    """The R+G+B view's warning for the member names in `differing`, or ""."""
    if not differing:
        return ""
    names = " and ".join(name.title() for name in differing)
    verb = "differs" if len(differing) == 1 else "differ"
    return f"{names} {verb} from Red; an edit here sets all three"


def histogram_for(histograms, mode: str, channel) -> tuple[np.ndarray, QColor | None] | None:
    """What the curve pane draws behind `mode`'s `channel`, as
    `(counts, tint)`, or None for a plain pane.

    `histograms` is `core/histogram.py`'s `tone_histograms` (red, green,
    blue, luma), or None when there is no image to count.

    - RGB's Red, Green and Blue: that channel's counts, in its `RGB_TINTS`
      colour.
    - RGB's R+G+B: the three pooled, untinted, which is what Levels' master
      channel plots.
    - Luminosity: the luma counts, untinted.
    - HSV, CMYK and Alpha: nothing. A hue angle, an ink amount and an
      opacity are not levels anything here counts, and a plot of some other
      quantity behind their curve would read as theirs.
    """
    from daubed.core.histogram import LUMA_ROW, TONE_ROWS

    if histograms is None:
        return None
    if mode == "rgb":
        if channel == LINKED_CHANNEL:
            return sum(histograms[TONE_ROWS.index(name)] for name in LINKED_MEMBERS), None
        if channel in RGB_TINTS:
            return histograms[TONE_ROWS.index(channel)], RGB_TINTS[channel]
        return None
    if mode == "luminosity":
        return histograms[LUMA_ROW], None
    return None


class CurveGraph(QWidget):
    """The 2D pane one channel's curve is drawn and dragged in.

    Split out from `OptionCurveField` rather than painted by it, so the
    geometry is in one place: `_to_pane` and `_to_curve` are each other's
    inverse and both the paint and the hit test go through them, which is the
    arrangement `offsets_dialog.PaneTransform` exists to keep.

    **A point may never cross a neighbour in x**, which is not a nicety: a
    tone curve has to be a function, exactly one output per input, and two
    points sharing an x has no meaning for `np.interp` or for the spline. The
    two endpoints are additionally pinned in x, since a curve that started at
    x=40 would leave 0..39 undefined.

    **The histogram is painted here, behind the grid, not by a
    `HistogramView` laid beside or under the pane.** That widget has its own
    margin and marker strip, so its level L would sit a few pixels from where
    this pane draws input L, and the bar would point at the wrong part of the
    curve. Each bar is centred on `_to_pane`'s x for its level instead, and
    painted through `histogram_view.paint_bars`, the same bar loop and
    percentile scale Levels draws with. It is display only: the curve, the
    handles and the hit test never read it.
    """

    points_changed = pyqtSignal(tuple)
    #: `(x, y)` under the pointer, or `None` when it leaves.
    hovered = pyqtSignal(object)
    #: One user gesture (a press through its release, or a right-click
    #: remove) begins and ends. Emitted before the first change, so a point
    #: a press adds belongs to the same gesture as the drag that follows.
    edit_started = pyqtSignal()
    edit_finished = pyqtSignal()

    #: Pane inset, in device-independent pixels, leaving room for a handle at
    #: an extreme corner to be drawn whole rather than clipped in half.
    MARGIN = 8
    #: How near a handle a press has to land to grab it rather than add one.
    GRAB_RADIUS = 7
    HANDLE = 3
    #: How far a histogram bar's colour goes from the pane's base toward its
    #: ink, so the grid and the curve stay the strongest marks on the pane.
    HISTOGRAM_STRENGTH = 0.3

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._points: tuple[tuple[int, int], ...] = ((0, 0), (255, 255))
        self._style = "spline"
        self._dragging: int | None = None
        self._gesture = False
        #: `(points, QColor)` curves drawn faint behind the editable one.
        self._ghosts: tuple = ()
        #: 256 level counts painted behind the grid, or None for none.
        self._histogram: np.ndarray | None = None
        self._histogram_tint: QColor | None = None
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)

    def sizeHint(self):
        """256 square: one pane pixel per curve level.

        Not the same number as the minimum, and the difference is what the
        dialog opens at. A layout given only a minimum opens *at* it, which
        measured 200 square, and at 200 a pane pixel is 1.28 levels, so a
        point cannot be placed on every value it can hold. The minimum stays
        lower so the dialog can still be made small.
        """
        return QSize(256, 256)

    def set_curve(self, points, style: str) -> None:
        """Display `points` without reporting them back as an edit, the same
        contract `show_value` has on every other field here."""
        self._points = tuple((int(x), int(y)) for x, y in points)
        self._style = style
        self._dragging = None
        self.update()

    def set_ghosts(self, ghosts) -> None:
        """Draw each `(points, colour)` faint behind the editable curve, for
        the linked view to show members that differ from the one on show."""
        self._ghosts = tuple(ghosts)
        self.update()

    def set_histogram(self, counts, tint: QColor | None = None) -> None:
        """Paint `counts`, 256 level counts, faint behind the grid, in
        `tint` or for None the palette's text colour. `counts` None leaves a
        plain pane."""
        if counts is None:
            self._histogram = None
            self._histogram_tint = None
        else:
            counts = np.asarray(counts, dtype=np.float64).reshape(-1)
            if counts.shape != (256,):
                raise ValueError(f"expected 256 counts, got {counts.shape}")
            self._histogram = counts
            self._histogram_tint = None if tint is None else QColor(tint)
        self.update()

    @property
    def histogram(self) -> np.ndarray | None:
        return self._histogram

    @property
    def histogram_tint(self) -> QColor | None:
        return self._histogram_tint

    @property
    def points(self) -> tuple[tuple[int, int], ...]:
        return self._points

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def _plot_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(
            self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN
        )

    def _to_pane(self, x: float, y: float) -> QPointF:
        """Curve space to pane space. y is inverted, so a higher output is
        higher on screen, which is the only way a tone curve is ever drawn."""
        rect = self._plot_rect()
        return QPointF(
            rect.left() + rect.width() * (x / 255.0),
            rect.bottom() - rect.height() * (y / 255.0),
        )

    def _to_curve(self, px: float, py: float) -> tuple[int, int]:
        rect = self._plot_rect()
        width = rect.width() or 1.0
        height = rect.height() or 1.0
        x = round((px - rect.left()) / width * 255.0)
        y = round((rect.bottom() - py) / height * 255.0)
        return (max(0, min(255, int(x))), max(0, min(255, int(y))))

    def bar_lefts(self, width: float) -> np.ndarray:
        """Each level's histogram bar left edge for bars `width` wide,
        centred on the x `_to_pane` draws that level's input at (its own
        arithmetic, vectorised, since this runs on every repaint of a drag)."""
        rect = self._plot_rect()
        return rect.left() + rect.width() * (np.arange(256) / 255.0) - width / 2.0

    def _handle_at(self, pos) -> int | None:
        for index, (x, y) in enumerate(self._points):
            pane = self._to_pane(x, y)
            if (
                abs(pane.x() - pos.x()) <= self.GRAB_RADIUS
                and abs(pane.y() - pos.y()) <= self.GRAB_RADIUS
            ):
                return index
        return None

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def _place(self, index: int, x: int, y: int) -> None:
        """Move point `index`, holding it inside its neighbours in x.

        An endpoint keeps its own x. An interior point is held one step clear
        of each neighbour rather than merely not equal to it, so a drag that
        runs past a neighbour stalls against it instead of swapping the two
        and turning the curve inside out under the hand.
        """
        points = list(self._points)
        last = len(points) - 1
        if index in (0, last):
            x = points[index][0]
        else:
            x = max(points[index - 1][0] + 1, min(points[index + 1][0] - 1, x))
        points[index] = (x, max(0, min(255, y)))
        self._points = tuple(points)
        self.update()
        self.points_changed.emit(self._points)

    def _insert(self, x: int, y: int) -> int | None:
        """Add a control point at `x`, or None if one is already there."""
        xs = [px for px, _ in self._points]
        if x in xs or not (0 <= x <= 255):
            return None
        index = sum(1 for px in xs if px < x)
        points = list(self._points)
        points.insert(index, (x, max(0, min(255, y))))
        self._points = tuple(points)
        self.update()
        self.points_changed.emit(self._points)
        return index

    def _remove(self, index: int) -> None:
        """Drop an interior point. The two endpoints stay, since a curve
        needs a value at 0 and at 255."""
        if index in (0, len(self._points) - 1):
            return
        points = list(self._points)
        del points[index]
        self._points = tuple(points)
        self.update()
        self.points_changed.emit(self._points)

    def mousePressEvent(self, event) -> None:
        index = self._handle_at(event.pos())
        if event.button() == Qt.RightButton:
            if index is not None:
                self.edit_started.emit()
                self._remove(index)
                self.edit_finished.emit()
            return
        if event.button() != Qt.LeftButton:
            return
        self._gesture = True
        self.edit_started.emit()
        if index is None:
            index = self._insert(*self._to_curve(event.pos().x(), event.pos().y()))
        self._dragging = index

    def mouseMoveEvent(self, event) -> None:
        x, y = self._to_curve(event.pos().x(), event.pos().y())
        self.hovered.emit((x, y))
        if self._dragging is None:
            return
        self._place(self._dragging, x, y)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = None
        if self._gesture:
            self._gesture = False
            self.edit_finished.emit()

    def leaveEvent(self, event) -> None:
        self.hovered.emit(None)
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        """Histogram, grid, then the curve as the LUT actually resolves it,
        then the handles.

        **The line drawn is `build_lut`'s own output**, sampled at all 256
        inputs, not an independent redraw of the interpolation. A pane that
        drew its own approximation of the spline would be a picture of a
        curve the image is not going through.
        """
        from daubed.core.tone_curve import build_lut

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        palette = self.palette()
        rect = self._plot_rect()

        painter.fillRect(self.rect(), palette.base())
        if self._histogram is not None:
            self._paint_histogram(painter, rect)
        grid = QColor(palette.mid().color())
        painter.setPen(QPen(grid, 1))
        for step in range(5):
            fraction = step / 4.0
            x = rect.left() + rect.width() * fraction
            y = rect.top() + rect.height() * fraction
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QPen(grid, 1, Qt.DotLine))
        painter.drawLine(self._to_pane(0, 0), self._to_pane(255, 255))

        for points, colour in self._ghosts:
            # The ghosts go through `build_lut` too, for the same reason.
            try:
                ghost = build_lut(points, self._style)
            except ValueError:
                continue
            faint = QColor(colour)
            faint.setAlpha(90)
            painter.setPen(QPen(faint, 1))
            painter.drawPolyline(
                QPolygonF([self._to_pane(x, int(ghost[x])) for x in range(256)])
            )

        enabled = self.isEnabled()
        ink = palette.text().color() if enabled else palette.mid().color()
        try:
            lut = build_lut(self._points, self._style)
        except ValueError:
            lut = None
        if lut is not None:
            polyline = QPolygonF([self._to_pane(x, int(lut[x])) for x in range(256)])
            painter.setPen(QPen(ink, 2))
            painter.drawPolyline(polyline)

        painter.setPen(QPen(ink, 1))
        painter.setBrush(palette.highlight() if enabled else palette.mid())
        for x, y in self._points:
            pane = self._to_pane(x, y)
            painter.drawRect(
                QRectF(
                    pane.x() - self.HANDLE,
                    pane.y() - self.HANDLE,
                    self.HANDLE * 2,
                    self.HANDLE * 2,
                )
            )
        painter.end()

    def _paint_histogram(self, painter: QPainter, rect: QRectF) -> None:
        """The bars, one level apart on the curve's own input axis and
        clipped to the plot, so the two end bars' outer halves stay out of
        the margin.

        **Mixed toward the base rather than drawn translucent.** When the
        pane is narrower than 256 pixels across, adjacent one-pixel bars
        overlap, and a translucent ink would darken every overlap into a
        stripe. Not antialiased, matching `HistogramView`.
        """
        palette = self.palette()
        enabled = self.isEnabled()
        if enabled and self._histogram_tint is not None:
            ink = self._histogram_tint
        else:
            ink = palette.text().color() if enabled else palette.mid().color()
        faint = blend(palette.base().color(), ink, self.HISTOGRAM_STRENGTH)
        width = max(rect.width() / 255.0, 1.0)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setClipRect(rect)
        paint_bars(painter, self._histogram, self.bar_lefts(width), width, rect, faint)
        painter.restore()


class OptionCurveField(QWidget):
    """A `CurveOption`'s whole editor: mode, style, channel, graph, readout.

    Exposes `show_value(value)` and `curve_changed(dict)`, the same two-member
    contract `OptionColourButton` satisfies, so `field_for_option` dispatches
    to it with no special case beyond naming the type.

    **It needs no `ShortcutOverride` fix.** The two widgets above it carry one
    because a spin box and a combo box each claim unmodified printable keys
    for themselves and so silently eat the bare tool keys. This is a container
    around a graph, and like `OptionCheckBox` it claims no letter of its own.
    Its three child combos are `OptionComboBox`es, which carry the fix already.

    **Reset clears the channel on show, not the whole option.** The dialog's
    own Restore Defaults button already does the whole option, so a second
    control doing the same thing would be the one reached for by mistake when
    what was meant was undoing the curve currently in front of the user.

    **It keeps its own undo, separate from the document's.** Nothing reaches
    the document until the dialog is accepted, so a mis-dragged point has no
    history item to take back, and a lost curve shape cannot be retyped the
    way a spin box value can. A step is the whole value plus the channel on
    show, recorded before a change and dropped again if the change turned out
    to be none. `show_value` never touches either list, since the dialog calls
    it to restate fields after ordinary edits.

    **R+G+B is a view, not a fourth curve.** It shows Red's points and writes
    each edit to Red, Green and Blue alike, so the first edit there overwrites
    whatever Green and Blue held; one Undo brings all three back. Until then
    the members that differ from Red are drawn faint in their own tints, and
    the readout says so while the pointer is off the graph.

    **The histogram behind the graph is handed in, never counted here.**
    `set_histograms` is the duck-typed hook `OperationDialog` looks for, the
    same arrangement as `set_undo_keys`: the dialog counts once when it opens
    and only when some field asks, since a count costs hundreds of
    milliseconds at 5000x5000, fine for an open and not fine per drag or per
    channel switch. Every switch after that only picks what to show out of
    what was handed over (`histogram_for`). A field built anywhere else, or
    with no document to count, is never handed anything and keeps a plain
    pane.
    """

    curve_changed = pyqtSignal(dict)

    def __init__(self, parent=None) -> None:
        from daubed.core.tone_curve import MODE_CHANNELS, MODES, STYLES, default_curves

        super().__init__(parent)
        self._mode_channels = MODE_CHANNELS
        self._value = {
            "mode": MODES[0],
            "style": "spline",
            "channels": default_curves(),
        }

        self._mode = OptionComboBox()
        for mode in MODES:
            label = mode.upper() if mode in ("rgb", "cmyk", "hsv") else mode.title()
            self._mode.addItem(label, mode)
        self._style = OptionComboBox()
        for style in STYLES:
            self._style.addItem({"line": "Straight", "spline": "Smooth"}[style], style)
        self._channel = OptionComboBox()

        self._graph = CurveGraph()
        #: `tone_histograms`' four rows, or None until a dialog hands them in.
        self._histograms: np.ndarray | None = None
        self._readout = QLabel("")
        #: The point under the pointer, or None off the graph.
        self._hover = None
        self._reset = QPushButton("Reset Channel")
        #: `(value, shown channel)` entries, newest last.
        self._undo: list[tuple[dict, str | None]] = []
        self._redo: list[tuple[dict, str | None]] = []
        #: True between `_record` and its `_settle`.
        self._pending = False
        self._undo_button = QToolButton()
        self._undo_button.setText("Undo")
        self._undo_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self._redo_button = QToolButton()
        self._redo_button.setText("Redo")
        self._redo_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self._undo_action = QAction("Undo", self)
        self._redo_action = QAction("Redo", self)
        self.addAction(self._undo_action)
        self.addAction(self._redo_action)
        self.set_undo_keys((), ())

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("Mode"))
        controls.addWidget(self._mode)
        controls.addWidget(QLabel("Channel"))
        controls.addWidget(self._channel)
        # "Style", not "Curve": the form row this whole widget sits on is
        # already labelled "Curve" by the schema, and the same word twice
        # on one row reads as two controls for the same thing.
        controls.addWidget(QLabel("Style"))
        controls.addWidget(self._style)
        controls.addStretch(1)
        # Up here rather than beside Reset Channel, and as tool buttons, so
        # the footer keeps room for the readout's longest note.
        controls.addWidget(self._undo_button)
        controls.addWidget(self._redo_button)

        # Sized for the longest note up front: a label that grew with its
        # text would widen the dialog each time the pointer left the graph.
        self._readout.setText(_linked_note(LINKED_MEMBERS[1:]))
        self._readout.setMinimumWidth(self._readout.sizeHint().width())
        self._readout.setText("")
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.addWidget(self._readout)
        footer.addStretch(1)
        footer.addWidget(self._reset)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self._graph)
        layout.addLayout(footer)

        self._mode.currentIndexChanged.connect(self._mode_picked)
        self._channel.currentIndexChanged.connect(self._channel_picked)
        self._style.currentIndexChanged.connect(self._style_picked)
        self._graph.points_changed.connect(self._points_edited)
        self._graph.hovered.connect(self._show_readout)
        self._graph.edit_started.connect(self._record)
        self._graph.edit_finished.connect(self._settle)
        self._reset.clicked.connect(self._reset_channel)
        self._undo_button.clicked.connect(self.undo)
        self._redo_button.clicked.connect(self.redo)
        self._undo_action.triggered.connect(self.undo)
        self._redo_action.triggered.connect(self.redo)

        self._refresh_channels()
        self._refresh_graph()
        self._sync_undo_buttons()

    # ------------------------------------------------------------------
    # Value
    # ------------------------------------------------------------------

    def show_value(self, value) -> None:
        """Display `value` without reporting it back as an edit."""
        from daubed.core.tone_curve import CHANNELS, IDENTITY

        channels = dict(value.get("channels", {}))
        self._value = {
            "mode": value.get("mode", self._value["mode"]),
            "style": value.get("style", self._value["style"]),
            "channels": {
                name: tuple((int(x), int(y)) for x, y in channels.get(name, IDENTITY))
                for name in CHANNELS
            },
        }
        for box, key in ((self._mode, "mode"), (self._style, "style")):
            blocked = box.blockSignals(True)
            box.show_value(self._value[key])
            box.blockSignals(blocked)
        self._refresh_channels()
        self._refresh_graph()

    def value(self) -> dict:
        return {
            "mode": self._value["mode"],
            "style": self._value["style"],
            "channels": dict(self._value["channels"]),
        }

    def show_value_undoably(self, value) -> None:
        """`show_value` as one undoable step, for Restore Defaults.

        A separate entry point rather than a flag on `show_value`, because the
        dialog also calls `show_value` to restate a field after an ordinary
        edit, and recording those would put phantom steps on the list.
        """
        self._record()
        self.show_value(value)
        self._remember()
        self._settle()

    # ------------------------------------------------------------------
    # In-dialog undo
    # ------------------------------------------------------------------

    def set_undo_keys(self, undo: tuple[str, ...], redo: tuple[str, ...]) -> None:
        """Bind Undo and Redo to `undo` and `redo`, an empty tuple meaning
        unbound.

        The caller passes the user's own `edit-undo` and `edit-redo` keys, so
        the field never names a key itself. The actions use the default
        window context: under a modal dialog the main window is not the
        active one, so its own Undo cannot fire and nothing clashes. A spin
        box or line edit added beside the graph later would take these keys
        for its own text undo while it has focus.
        """
        for action, button, sequence, text in (
            (self._undo_action, self._undo_button, undo, "Undo the last curve edit"),
            (self._redo_action, self._redo_button, redo, "Redo the curve edit just undone"),
        ):
            keys = [QKeySequence(key) for key in sequence]
            action.setShortcuts(keys)
            shown = keys[0].toString(QKeySequence.NativeText) if keys else ""
            button.setToolTip(f"{text} ({shown})" if shown else text)

    # ------------------------------------------------------------------
    # Histogram
    # ------------------------------------------------------------------

    def set_histograms(self, histograms) -> None:
        """Keep `histograms`, `core/histogram.py`'s `tone_histograms` for the
        image being adjusted (None for none), and paint whatever of it the
        mode and channel on show call for."""
        self._histograms = None if histograms is None else np.asarray(histograms)
        self._refresh_histogram()

    def _refresh_histogram(self) -> None:
        shown = histogram_for(
            self._histograms, self._value["mode"], self._channel.currentData()
        )
        if shown is None:
            self._graph.set_histogram(None)
        else:
            self._graph.set_histogram(*shown)

    def undo(self) -> None:
        self._step(self._undo, self._redo)

    def redo(self) -> None:
        self._step(self._redo, self._undo)

    def _state(self) -> tuple[dict, str | None]:
        return (self.value(), self._channel.currentData())

    def _record(self) -> None:
        """Push the state about to be changed. `_settle` decides whether the
        change was real."""
        if self._pending:
            self._settle()
        self._undo.append(self._state())
        self._pending = True

    def _settle(self) -> None:
        """Keep the step `_record` pushed only if the value moved.

        A click on a handle without moving it, or Reset on a channel already
        at the identity, leaves nothing to undo, and must not clear Redo
        either: only a kept step does.
        """
        if not self._pending:
            return
        self._pending = False
        if self._undo and self._undo[-1][0] == self.value():
            self._undo.pop()
        else:
            self._redo.clear()
        self._sync_undo_buttons()

    def _step(self, source: list, target: list) -> None:
        """Pop from `source`, push the current state to `target`, and show
        the popped one.

        **Reported through `curve_changed`**, unlike `show_value`: from the
        dialog's side an undo is an edit, and that signal is what moves its
        values and the preview.
        """
        if self._pending:
            self._settle()
        if not source:
            return
        value, channel = source.pop()
        target.append(self._state())
        self._value = {
            "mode": value["mode"],
            "style": value["style"],
            "channels": dict(value["channels"]),
        }
        for box, key in ((self._mode, "mode"), (self._style, "style")):
            blocked = box.blockSignals(True)
            box.show_value(self._value[key])
            box.blockSignals(blocked)
        self._refresh_channels()
        blocked = self._channel.blockSignals(True)
        self._channel.setCurrentIndex(max(0, self._channel.findData(channel)))
        self._channel.blockSignals(blocked)
        self._remember()
        self._refresh_graph()
        self._sync_undo_buttons()
        self.curve_changed.emit(self.value())

    def _sync_undo_buttons(self) -> None:
        self._undo_button.setEnabled(bool(self._undo))
        self._redo_button.setEnabled(bool(self._redo))

    def disable_choice(self, choice: str, reason: str) -> None:
        """Grey one mode on this document, keeping the rest usable.

        The entry stays on the list rather than being dropped from it, so the
        mode can be seen to exist and the reason read, which is the same
        treatment an unbuilt option gets everywhere else here.
        """
        index = self._mode.findData(choice)
        if index < 0:
            return
        item = self._mode.model().item(index)
        if item is not None:
            item.setEnabled(False)
            item.setToolTip(reason)

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def _refresh_channels(self) -> None:
        """Repopulate the channel list for the current mode, keeping the
        selected channel if this mode also has one by that name.

        Failing that, the channel remembered from the last editor this session
        (which is what a newly built one, with nothing selected yet, opens
        on), and failing that the mode's first entry, R+G+B in RGB mode.
        """
        wanted = self._channel.currentData()
        blocked = self._channel.blockSignals(True)
        self._channel.clear()
        if self._value["mode"] == "rgb":
            self._channel.addItem("R+G+B", LINKED_CHANNEL)
        for name, label in self._mode_channels[self._value["mode"]]:
            self._channel.addItem(label, name)
        index = self._channel.findData(wanted)
        if index < 0:
            index = self._channel.findData(_last_channel)
        self._channel.setCurrentIndex(max(0, index))
        self._channel.blockSignals(blocked)

    def _remember(self) -> None:
        global _last_channel
        _last_channel = self._channel.currentData()

    def _refresh_graph(self) -> None:
        from daubed.core.tone_curve import IDENTITY

        channel = self._channel.currentData()
        if channel == LINKED_CHANNEL:
            channel = LINKED_MEMBERS[0]
        points = self._value["channels"].get(channel, IDENTITY)
        self._graph.set_curve(points, self._value["style"])
        self._refresh_ghosts()
        self._refresh_histogram()

    def _differing_members(self) -> tuple[str, ...]:
        """The linked members whose curve differs from Red's, or () outside
        the linked view."""
        if self._channel.currentData() != LINKED_CHANNEL:
            return ()
        channels = self._value["channels"]
        first = channels[LINKED_MEMBERS[0]]
        return tuple(name for name in LINKED_MEMBERS[1:] if channels[name] != first)

    def _refresh_ghosts(self) -> None:
        """Ghost the differing members and restate the readout's note."""
        differing = self._differing_members()
        self._graph.set_ghosts(
            (self._value["channels"][name], RGB_TINTS[name]) for name in differing
        )
        self._show_readout(self._hover)

    def _mode_picked(self, _index: int) -> None:
        self._record()
        self._value["mode"] = self._mode.currentData()
        self._refresh_channels()
        self._remember()
        self._refresh_graph()
        self._settle()
        self.curve_changed.emit(self.value())

    def _channel_picked(self, _index: int) -> None:
        self._remember()
        self._refresh_graph()

    def _style_picked(self, _index: int) -> None:
        self._record()
        self._value["style"] = self._style.currentData()
        self._refresh_graph()
        self._settle()
        self.curve_changed.emit(self.value())

    def _edited_channels(self) -> tuple[str, ...]:
        """The stored channels an edit on show writes: three for R+G+B."""
        channel = self._channel.currentData()
        if channel is None:
            return ()
        return LINKED_MEMBERS if channel == LINKED_CHANNEL else (channel,)

    def _points_edited(self, points) -> None:
        names = self._edited_channels()
        if not names:
            return
        for name in names:
            self._value["channels"][name] = tuple(points)
        if len(names) > 1:
            # Not `_refresh_graph`: that would drop the drag in progress.
            self._refresh_ghosts()
        self.curve_changed.emit(self.value())

    def _reset_channel(self) -> None:
        from daubed.core.tone_curve import IDENTITY

        names = self._edited_channels()
        if not names:
            return
        self._record()
        for name in names:
            self._value["channels"][name] = IDENTITY
        self._refresh_graph()
        self._settle()
        self.curve_changed.emit(self.value())

    def _show_readout(self, point) -> None:
        """In/Out under the pointer; off the graph, the linked view's note
        when Green or Blue differs from Red, else nothing."""
        self._hover = point
        if point is not None:
            self._readout.setText(f"In: {point[0]}   Out: {point[1]}")
            return
        self._readout.setText(_linked_note(self._differing_members()))

    def setToolTip(self, text: str) -> None:
        """Forwarded to the children, not just recorded on the container, for
        `OptionSliderField.setToolTip`'s reason: an assertion that reads the
        container's own property back passes whether or not anything the user
        can hover ever shows the text."""
        super().setToolTip(text)
        for child in (self._mode, self._channel, self._style, self._graph):
            child.setToolTip(text)

    def setStatusTip(self, text: str) -> None:
        super().setStatusTip(text)
        for child in (self._mode, self._channel, self._style, self._graph):
            child.setStatusTip(text)


def field_for_option(
    option: Option,
    value,
    on_change: Callable[[object], None],
    *,
    allow_slider: bool = False,
    unit_beside: bool = False,
    disabled_choices: tuple[tuple[str, str], ...] = (),
) -> (
    OptionSpinBox
    | OptionDoubleSpinBox
    | OptionComboBox
    | OptionCheckBox
    | OptionColourButton
    | OptionCurveField
    | OptionSliderField
    | OptionFloatSliderField
):
    """Build and wire the widget for one option, showing `value`.

    An unbuilt option (`option.unbuilt_reason` set) comes back disabled,
    carrying its reason on both tips, and never connected: the established
    treatment, so a deliberate refusal reads as a roadmap rather than an
    oversight, and a disabled control cannot store a value nothing reads.

    A built option calls `on_change(new_value)` on every edit. What that does
    is the caller's business: `ToolOptionsStrip` writes straight through to
    the tool the way it always did, and `ui/operation_dialog.py` collects it
    into a local dict until the dialog is accepted.

    `IndexOption` renders through the same branch as `IntOption`: the two are
    structurally identical, so the spin box needs no dispatch of its own to
    tell them apart.

    `allow_slider` is keyword-only and defaults `False`, answering a
    different question from the schema's own `slider` flag: "is this option
    slider-shaped" and "does this surface have room for a slider" are two
    different questions, so a surface only gains sliders by opting in.
    `OperationDialog` and `ToolOptionsStrip` both do; the strip is
    width-budgeted, so a tool option flagged `slider=True` there is a width
    decision, re-measured with `tools/chrome_density.py`. A `FloatOption`
    with `slider=True` gets `OptionFloatSliderField` under the same gate.

    `unit_beside` is keyword-only and defaults `False` for the same reason:
    where a number's unit goes is the surface's call. True leaves the box
    holding the number alone; a slider field draws the unit after its spin
    box itself, and a bare box's unit is drawn by its row, which the caller
    builds with `option_row`. The dialogs opt in; the tool options strip,
    width-budgeted, keeps the unit in the box.

    **The connect block below needs no branch for the slider field.** Because
    `OptionSliderField` exposes the same `valueChanged` signal a plain spin
    box does (`float` for the float field), both the final `else` here and
    the unbuilt early return above already cover it without change.

    `disabled_choices` is `OptionState`'s per-choice refusal, applied to
    whichever field offers a `disable_choice` method (the combo box and the
    curve field's mode list) and ignored by the rest.
    Handled here rather than at each call site so both surfaces that render a
    schema refuse a choice the same way, the same reason the two
    hard-won widget behaviours live in this module at all.
    """
    if isinstance(option, (TextOption, RemapOption)):
        raise TypeError(
            f"{option.name!r} is a {type(option).__name__}, which has no generic field; "
            "the operation's own dialog builds its editor (override _make_field)"
        )
    if isinstance(option, ChoiceOption):
        field = _combo_for(option, value)
    elif isinstance(option, BoolOption):
        field = _checkbox_for(option, value)
    elif isinstance(option, ColourOption):
        field = _colour_button_for(option, value)
    elif isinstance(option, CurveOption):
        field = _curve_for(option, value)
    elif isinstance(option, GradientOption):
        field = _gradient_for(option, value)
    elif isinstance(option, PoolOption):
        field = _pool_for(option, value)
    elif isinstance(option, FloatOption) and allow_slider and option.slider:
        field = _float_slider_for(option, value, unit_beside)
    elif isinstance(option, FloatOption):
        field = _double_spin_for(option, value, unit_beside)
    elif allow_slider and getattr(option, "slider", False):
        field = _slider_for(option, value, unit_beside)
    else:
        field = _spin_for(option, value, unit_beside)

    # Ahead of the unbuilt early return, so a field that is disabled outright
    # still carries the per-choice reasons rather than losing them: the two
    # answer different questions and a widget can need both.
    for choice, reason in disabled_choices:
        disable = getattr(field, "disable_choice", None)
        if disable is not None:
            disable(choice, reason)

    if not option.is_built:
        field.setEnabled(False)
        field.setStatusTip(option.unbuilt_reason)
        field.setToolTip(option.unbuilt_reason)
        return field

    if isinstance(option, CurveOption):
        field.curve_changed.connect(on_change)
        return field
    if isinstance(option, GradientOption):
        field.gradient_changed.connect(on_change)
        return field
    if isinstance(option, PoolOption):
        field.pool_changed.connect(on_change)
        return field

    if isinstance(option, ChoiceOption):
        field.currentIndexChanged.connect(
            lambda index, box=field: on_change(box.itemData(index))
        )
    elif isinstance(option, BoolOption):
        field.toggled.connect(on_change)
    elif isinstance(option, ColourOption):
        field.colour_changed.connect(on_change)
    else:
        field.valueChanged.connect(on_change)
    return field


def _spin_for(option, value, unit_beside=False) -> OptionSpinBox:
    field = OptionSpinBox()
    field.setRange(option.minimum, option.maximum)
    field.setValue(int(value))
    # `IndexOption` has no `suffix` field: a palette index has no unit to
    # display, so `getattr` rather than a direct read keeps this branch
    # shared with `IntOption` instead of needing its own.
    if getattr(option, "suffix", "") and not unit_beside:
        field.setSuffix(option.suffix)
    return field


def _double_spin_for(option, value, unit_beside=False) -> OptionDoubleSpinBox:
    field = OptionDoubleSpinBox()
    field.setDecimals(option.decimals)
    field.setRange(option.minimum, option.maximum)
    field.setSingleStep(option.single_step)
    # Without this the box reports every keystroke, so typing "1.25" walks the
    # preview through 1, then 1.2, then 1.25.
    field.setKeyboardTracking(False)
    field.setValue(float(value))
    if option.suffix and not unit_beside:
        field.setSuffix(option.suffix)
    return field


def _slider_for(option, value, unit_beside=False) -> OptionSliderField:
    suffix = getattr(option, "suffix", "")
    field = OptionSliderField(
        option.minimum,
        option.maximum,
        suffix="" if unit_beside else suffix,
        gradient=getattr(option, "gradient", ""),
        unit=suffix.strip() if unit_beside else None,
    )
    field.setValue(int(value))
    return field


def _float_slider_for(option, value, unit_beside=False) -> OptionFloatSliderField:
    field = OptionFloatSliderField(
        option.minimum,
        option.maximum,
        option.decimals,
        option.single_step,
        suffix="" if unit_beside else option.suffix,
        unit=option.suffix.strip() if unit_beside else None,
    )
    field.setValue(float(value))
    return field


def _checkbox_for(option, value) -> OptionCheckBox:
    field = OptionCheckBox()
    field.show_value(value)
    return field


def _colour_button_for(option, value) -> OptionColourButton:
    field = OptionColourButton()
    field.show_value(value)
    return field


def _curve_for(option, value) -> OptionCurveField:
    field = OptionCurveField()
    field.show_value(value)
    return field


def _gradient_for(option, value):
    # Imported here: that module imports `OptionColourButton` from this one.
    from daubed.ui.gradient_stops_field import OptionGradientField

    field = OptionGradientField(alpha=option.alpha, midpoints=option.midpoints)
    field.set_stop_limits(option.min_stops, option.max_stops)
    field.show_value(value)
    return field


def _pool_for(option, value):
    # Imported here: that module imports `OptionSpinBox` from this one.
    from daubed.ui.pool_field import PoolField

    field = PoolField()
    field.show_value(value)
    return field


def _combo_for(option: ChoiceOption, value) -> OptionComboBox:
    field = OptionComboBox(option=option)
    for index, (choice, label) in enumerate(option.choices):
        # The value rides along as item data rather than being recovered
        # from the label: the label is what the user reads and may be
        # rewritten, the value is what a settings file already holds.
        field.addItem(label, choice)
        tip = option.tip_for(choice)
        if tip:
            field.setItemData(index, tip, Qt.ToolTipRole)
    field._refresh_choice_icons()
    field.show_value(value)
    return field


__all__ = [
    "CurveGraph",
    "OptionCheckBox",
    "OptionColourButton",
    "OptionComboBox",
    "OptionCurveField",
    "OptionSliderField",
    "OptionSpinBox",
    "UnitLabel",
    "ValueResetButton",
    "ValueResetRow",
    "align_unit_labels",
    "field_for_option",
    "format_value",
    "has_value_reset",
    "histogram_for",
    "option_row",
]
