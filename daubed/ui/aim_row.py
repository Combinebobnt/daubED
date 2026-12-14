"""The Aim row: choose a target hue, saturation or lightness (or take all
three from a colour), press Aim, and the owning dialog sets the sliders that
put its region's average or median there, as one edit.

The row holds no maths and no document: the owner hands it `now(kind)`, the
region's figures under the current sliders (or a refusal string), `aim(target)`,
which solves (`ops/aim.py`), sets its own sliders and returns the `Solution`,
and `region_name()`, what is measured in words for the Measure row. Optional
`pick` (a live-document sampler, as the colour pickers take) and
`choose_colour` (a colour dialog) fill the targets.

**Collapsed by default, behind a toggle whose state lasts the session**
(`AimRow.expanded`, a class attribute, never persisted). Collapsed, `now` is
never asked, so a dialog opens as fast as before; the first expand pays for
gathering the samples.

**Targets track the region until the user takes them over.** While the row is
untouched, every measurement fills the three targets with what it found,
unticked, so each slider starts where the region is rather than on a value
that reads as a choice. Any tick, target edit, Use Current, pick or chosen
colour takes them over for the life of the row. Every programmatic fill goes
through `show_value`, which moves spin and slider together and reports no
edit. Edited targets move nothing until Aim, so editing one never fights a
slider drag; editing one ticks it, and Return in one aims.

**Each label holds a fixed height**, its longest text wrapped at the labels'
real width, recomputed on resize, so a rewrap never resizes the dialog under
the pointer. The notes label reserves two lines (or the longest single note),
shows notes in priority order while they fit and puts the rest in its tooltip.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import QEvent, QRect, Qt, QTimer
from PyQt5.QtGui import QPainter
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core import target_solve
from daubed.ui import modal_pick
from daubed.ui.gradient_bars import aim_target_stops
from daubed.ui.option_fields import OptionSliderField

TOGGLE_TEXT = "Aim at a target"
TICK_FIRST = "Tick a figure to aim at."
NO_DOCUMENT = "Nothing to measure without an image."
TRANSPARENT_PICK = "That pixel is transparent; pick a visible one."
PICK_PROMPT = "Click a pixel with the colour to aim at, or press Esc."
PICKED = "Targets set from the colour. Untick any you don't want to aim."
GUIDE_TICK = "Tick a figure, or edit its value, to choose what to aim at."
GUIDE_AIM = "Press Aim: the sliders above move so the ticked figures land there."
TOGGLE_TIP = (
    "Choose the hue, saturation or lightness the region's average or median "
    "should have, then Aim to set the sliders that get it there."
)
AIM_TIP = (
    "Move the sliders above so the ticked figures land on their targets, as one "
    "edit. You can still adjust them before OK."
)
USE_CURRENT_TIP = "Set the targets to what the region measures now, a starting point to edit."

#: Ends the last visible note when more are in the tooltip.
OVERFLOW_MARKER = "(+{} more, hover)"

#: How far (deg or %, after rounding) an unticked figure must move for the
#: row to say so.
MOVED_TOO_THRESHOLD = 3

#: `(name, label, maximum, suffix, default)` per target.
FIGURES = (
    ("hue", "Hue", 359, " deg", 0),
    ("saturation", "Saturation", 100, " %", 50),
    ("lightness", "Lightness", 100, " %", 50),
)

_TARGET_TIPS = {
    "hue": "The hue the region's average or median should reach. Editing it ticks Hue.",
    "saturation": (
        "The saturation the region's average or median should reach: how far "
        "from grey, 0 for grey. Editing it ticks Saturation."
    ),
    "lightness": (
        "The lightness the region's average or median should reach: 0 black, "
        "100 white. Editing it ticks Lightness."
    ),
}


def moved_note(name: str, before: int, after: int) -> str:
    label = dict((n, text) for n, text, *_r in FIGURES)[name]
    unit = " deg" if name == "hue" else " %"
    return (
        f"{label} moved too, {before}{unit} to {after}{unit}. "
        f"To hold it, tick {label} and set it to {before}{unit}."
    )


#: The longest notes that can show, each its own line. The notes label
#: reserves room for the longest of these whole, or two lines.
LONGEST_NOTES = (
    target_solve.SPREAD_NOTE,
    "Saturation reached 100 %; the targets pull against each other.",
    moved_note("saturation", 100, 100),
    moved_note("lightness", 100, 100),
    "Switched to Shift by.",
    PICKED,
    PICK_PROMPT,
)


def _whole(stats, name: str):
    """`name`'s figure as the row shows it: a whole number, or None for no hue."""
    if name == "hue":
        return None if stats.hue is None else round(stats.hue) % 360
    return round(getattr(stats, name))


def figures_text(stats, names, asked=None) -> str:
    """`hue 12 deg, saturation 48 %, lightness 41 %`, for `names` only, each
    followed by `(asked N)` where `asked` names a different whole number."""
    asked = asked or {}
    parts = []
    for name in ("hue", "saturation", "lightness"):
        if name not in names:
            continue
        value = _whole(stats, name)
        unit = " deg" if name == "hue" else " %"
        part = f"{name} none" if value is None else f"{name} {value}{unit}"
        if name in asked and asked[name] is not None and int(round(asked[name])) != value:
            part += f" (asked {int(round(asked[name]))})"
        parts.append(part)
    return ", ".join(parts)


def _moved_notes(solution, ticked) -> list[str]:
    """One note per unticked figure the Aim moved by `MOVED_TOO_THRESHOLD` or more."""
    before, after = solution.before, solution.after
    if before is None or after is None:
        return []
    notes = []
    for name, *_rest in FIGURES:
        if name in ticked:
            continue
        was, now = _whole(before, name), _whole(after, name)
        if was is None or now is None:
            continue
        moved = abs(now - was)
        if name == "hue":
            moved = min(moved, 360 - moved)
        if moved >= MOVED_TOO_THRESHOLD:
            notes.append(moved_note(name, was, now))
    return notes


def _reserved_height(label: QLabel, lines, width: int) -> int:
    """Height `lines` (each its own paragraph) take wrapped at `width`."""
    metrics = label.fontMetrics()
    total = 0
    for line in lines:
        total += metrics.boundingRect(
            QRect(0, 0, max(1, width), 10_000), Qt.TextWordWrap, line
        ).height()
    return total + 2


class _ElidedLabel(QLabel):
    """One line that elides to its width at paint time, with the full text in
    `text()` and its tooltip. Never written back shortened: a label whose
    text follows its own width is a layout reading back its own output."""

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def set_full_text(self, text: str) -> None:
        self.setText(text)
        self.setToolTip(text)

    def full_text(self) -> str:
        return self.text()

    def shown_text(self) -> str:
        """What is painted: the text elided to the label's width."""
        return self.fontMetrics().elidedText(
            self.text(), Qt.ElideRight, self.contentsRect().width()
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        self.style().drawItemText(
            painter, self.contentsRect(), int(self.alignment()), self.palette(),
            self.isEnabled(), self.shown_text(), self.foregroundRole(),
        )
        painter.end()


@dataclass
class _Aimed:
    solution: target_solve.Solution
    #: The targets asked, by figure name, ticked ones only.
    asked: dict
    notes: tuple


class AimRow(QWidget):
    #: Expanded or collapsed, shared by every Aim row for the session.
    expanded = False

    def __init__(self, now, aim, *, pick=None, choose_colour=None, region_name=None,
                 standing_note="", aim_tip=AIM_TIP, guide_aim=GUIDE_AIM, collapsible=True,
                 parent=None) -> None:
        """`collapsible` False is for a row that is the whole of its own
        window: always expanded, no toggle, and the shared `expanded` left alone.
        `aim_tip` and `guide_aim` say where the sliders Aim moves are."""
        super().__init__(parent)
        self._now = now
        self._aim = aim
        self._choose_colour = choose_colour
        self._region_name = region_name or (lambda: "the region")
        self._aim_tip = aim_tip
        self._guide_aim = guide_aim
        #: A note true of every reading, shown after any Aim's own.
        self._standing = (standing_note,) if standing_note else ()
        self._aimed: _Aimed | None = None
        #: The last measurement: a `Stats`, or why there is none (a string).
        self._stats = None
        #: Why the last measurement found nothing to aim, or None.
        self._refusal = None
        #: Set by any user choice of target; until then targets track the region.
        self.touched = False
        #: The notes to place, in priority order, or None while a pick message shows.
        self._notes: tuple = self._standing
        self._settled = False
        self._picker = modal_pick.ModalColourPick(
            self, self.take_colour, pick, missed=self._show_message
        )

        self.toggle = QToolButton()
        self.toggle.setText(TOGGLE_TEXT)
        self.toggle.setCheckable(True)
        self.toggle.setAutoRaise(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setToolTip(TOGGLE_TIP)
        self.toggle.toggled.connect(self._set_expanded)

        self.body = QWidget()
        self.measure_combo = QComboBox()
        for value, label in ((target_solve.MEAN, "Average"), (target_solve.MEDIAN, "Median")):
            self.measure_combo.addItem(label, value)
        self.measure_combo.setToolTip(
            "Aim the average of the region, or its median: the middle value, "
            "which a few outlying colours cannot pull."
        )
        self.measure_combo.currentIndexChanged.connect(lambda _i: self.refresh())
        #: What is measured, in words, beside the Measure combo.
        self.region_label = _ElidedLabel()

        self.ticks: dict = {}
        self.fields: dict = {}
        self.spins: dict = {}
        for name, label, maximum, suffix, default in FIGURES:
            tick = QCheckBox(label)
            tick.toggled.connect(self._tick_toggled)
            tick.setToolTip(f"Aim the region's {label.lower()}. Editing the value ticks this.")
            field = OptionSliderField(0, maximum, suffix=suffix)
            # A typed target moves nothing until Aim, so the slider following
            # the digits is harmless, and without tracking typing never ticks.
            field.spin.setKeyboardTracking(True)
            field.spin.setWrapping(name == "hue")
            field.show_value(default)
            field.setToolTip(_TARGET_TIPS[name])
            field.valueChanged.connect(lambda _v, name=name: self._target_edited(name))
            field.spin.installEventFilter(self)
            self.ticks[name], self.fields[name], self.spins[name] = tick, field, field.spin
        self.fields["hue"].set_gradient(aim_target_stops("hue", 0))
        self._refresh_bars()

        self.use_current_button = self._button("Use Current", self.use_current, USE_CURRENT_TIP)
        self.pick_button = self._button("Pick from Image", self._start_pick, "")
        reason = self._picker.unavailable_reason
        self.pick_button.setEnabled(not reason)
        self.pick_button.setToolTip(
            reason or "Take the targets from a pixel of the active layer. Esc cancels."
        )
        self.choose_button = None
        if choose_colour is not None:
            self.choose_button = self._button(
                "Choose Colour...", self._choose, "Take the targets from a colour you choose."
            )
        self.aim_button = self._button("Aim", self.aim_now, aim_tip)

        # Measure across the top, so the region name has the full width;
        # targets down the left, buttons in a column beside them, Aim last.
        # A separate button row would cost a line of height.
        measure = QHBoxLayout()
        measure.setContentsMargins(0, 0, 0, 0)
        measure.addWidget(QLabel("Measure"))
        measure.addWidget(self.measure_combo)
        measure.addWidget(self.region_label, 1)
        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setVerticalSpacing(3)
        controls.addLayout(measure, 0, 0, 1, 3)
        for row, (name, *_rest) in enumerate(FIGURES, start=1):
            controls.addWidget(self.ticks[name], row, 0)
            controls.addWidget(self.fields[name], row, 1)
        column = (self.use_current_button, self.pick_button, self.choose_button, self.aim_button)
        buttons = [button for button in column if button is not None]
        for row, button in enumerate(buttons, start=1):
            controls.addWidget(button, row, 2)
        controls.setColumnStretch(1, 1)

        self.figures = QLabel()
        self.figures.setWordWrap(True)
        self.figures.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.figures.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.notes.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

        body = QGridLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setVerticalSpacing(3)
        body.addLayout(controls, 0, 0)
        body.addWidget(self.figures, 1, 0)
        body.addWidget(self.notes, 2, 0)

        # Read once installed: a layout with no widget above it measures 0 wide.
        # Replaced at the real width once the row is laid out.
        self._reserve(controls.minimumSize().width())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toggle, 0, Qt.AlignLeft)
        layout.addWidget(self.body)

        self.toggle.blockSignals(True)
        self.toggle.setChecked(AimRow.expanded or not collapsible)
        self.toggle.blockSignals(False)
        if collapsible:
            self._set_expanded(AimRow.expanded)
        else:
            self.toggle.hide()
            self.refresh()

    @staticmethod
    def _button(text, slot, tip) -> QPushButton:
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.setToolTip(tip)
        button.clicked.connect(slot)
        return button

    # ------------------------------------------------------------------
    # Reserved heights

    def _figure_texts(self):
        line_one = "Now: hue 359 deg, saturation 100 %, lightness 100 %"
        seconds = (
            GUIDE_TICK,
            self._guide_aim,
            "After Aim: hue 359 deg (asked 358), saturation 100 % (asked 99), "
            "lightness 100 % (asked 99)",
        )
        return line_one, seconds

    def reserve_heights(self, width: int) -> tuple[int, int]:
        """`(figures, notes)` heights holding their longest texts at `width`."""
        line_one, seconds = self._figure_texts()
        figures = _reserved_height(self.figures, (line_one,), width) + max(
            _reserved_height(self.figures, (text,), width) - 2 for text in seconds
        )
        two_lines = 2 * self.notes.fontMetrics().lineSpacing() + 2
        # With the overflow marker, which can land on the first note.
        notes = max(
            two_lines,
            *(
                _reserved_height(self.notes, (f"{note} {OVERFLOW_MARKER.format(9)}",), width)
                for note in (*self._standing, *LONGEST_NOTES)
            ),
        )
        return figures, notes

    def _reserve(self, width: int) -> None:
        """Fix both labels' heights for their longest texts at `width`."""
        figures, notes = self.reserve_heights(width)
        #: The width the reserves were taken at, which the notes flow at too.
        self._width = width
        # Only on change: a fixed height set from a resize is a layout loop.
        if self.figures.maximumHeight() != figures:
            self.figures.setFixedHeight(figures)
        if self.notes.maximumHeight() != notes:
            self.notes.setFixedHeight(notes)

    def _reserve_at_real_width(self) -> None:
        # `isHidden`, not `isVisible`: the resizes at show and at expand
        # arrive before Qt marks the widget visible.
        if self.body.isHidden() or self.width() <= 0:
            return
        self._reserve(self.width())
        self._flow_notes()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reserve_at_real_width()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._reserve_at_real_width()
        if not self._settled and not self.body.isHidden():
            self._settled = True
            # Once, at show: a dialog opened already expanded drops the height
            # it was first laid out at for the smaller real-width reserve.
            QTimer.singleShot(0, self._settle)

    def _settle(self) -> None:
        window = self.window()
        if window is not None and window.isVisible():
            window.adjustSize()

    # ------------------------------------------------------------------
    # Targets

    def kind(self) -> str:
        return self.measure_combo.currentData()

    def ticked(self) -> tuple:
        return tuple(name for name, *_r in FIGURES if self.ticks[name].isChecked())

    def target(self) -> target_solve.Target:
        aimed = {
            name: float(self.spins[name].value()) if self.ticks[name].isChecked() else None
            for name, *_rest in FIGURES
        }
        return target_solve.Target(self.kind(), **aimed)

    def set_targets(self, values: dict, *, tick: bool) -> None:
        """Fill the targets from `values` without reporting an edit (a None
        hue unticks Hue when `tick`), ticking each filled one when `tick`,
        else keeping the boxes as they are."""
        for name, *_rest in FIGURES:
            if name not in values:
                continue
            value = values[name]
            if value is not None:
                self.fields[name].show_value(int(value))
            if tick:
                self.ticks[name].setChecked(value is not None)
        self._refresh_bars()
        self._update_buttons()

    def _refresh_bars(self) -> None:
        hue = self.fields["hue"].value()
        for name in ("saturation", "lightness"):
            self.fields[name].set_gradient(aim_target_stops(name, hue))

    def _target_edited(self, name: str) -> None:
        self.touched = True
        if name == "hue":
            self._refresh_bars()
        if self.ticks[name].isChecked():
            self._drop_result()
        else:
            self.ticks[name].setChecked(True)

    def _tick_toggled(self, _on: bool) -> None:
        self.touched = True
        self._drop_result()

    def _drop_result(self) -> None:
        self._aimed = None
        self._render()

    def eventFilter(self, watched, event) -> bool:
        if (
            event.type() == QEvent.KeyPress
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
            and watched in self.spins.values()
        ):
            watched.interpretText()
            if self.aim_button.isEnabled():
                self.aim_now()
                event.accept()
                return True
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------
    # Display

    def _set_expanded(self, on: bool) -> None:
        AimRow.expanded = bool(on)
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(bool(on))
        if not on:
            self._picker.cancel()
        elif self.isVisible():
            # An expand on screen; at construction the width is not real yet.
            self._reserve_at_real_width()
        self.refresh()

    def refresh(self) -> None:
        """Re-measure the region under the owner's current sliders. Clears
        the last Aim's result, since a later edit moved them, and while the
        row is untouched moves the targets to what it measured."""
        self._aimed = None
        if not self.toggle.isChecked():
            return
        now = self._now(self.kind())
        self._stats = now
        self._refusal = now if isinstance(now, str) else None
        if self._refusal is None and not self.touched:
            values = {"saturation": now.saturation, "lightness": now.lightness}
            if now.hue is not None:
                values["hue"] = round(now.hue) % 360
            self.set_targets({k: round(v) for k, v in values.items()}, tick=False)
        self._notes = self._standing
        self._render()

    def _render(self) -> None:
        """Show the last measurement and Aim, measuring nothing."""
        if not self.toggle.isChecked() or self._stats is None:
            self._update_buttons()
            return
        name = "" if self._refusal is not None else self._region_name()
        self.region_label.set_full_text(f"of {name}" if name else "")
        if self._refusal is not None:
            self.figures.setText(self._refusal)
            self._notes = ()
            self._flow_notes()
            self._update_buttons()
            return
        lines = [f"Now: {figures_text(self._stats, ('hue', 'saturation', 'lightness'))}"]
        if self._aimed is not None:
            after = self._aimed.solution.after or self._stats
            lines.append(
                f"After Aim: {figures_text(after, tuple(self._aimed.asked), self._aimed.asked)}"
            )
            self._notes = self._aimed.notes
        else:
            lines.append(self._guide_aim if self.ticked() else GUIDE_TICK)
            if self._notes is not None:
                # A pick message (None) stays until the next measurement.
                self._notes = self._standing
        self.figures.setText("\n".join(lines))
        self._flow_notes()
        self._update_buttons()

    def _flow_notes(self) -> None:
        """Place `_notes` in priority order while they fit the reserve; the
        rest go to the tooltip, marked on the last visible line."""
        if self._notes is None:
            return
        notes = list(self._notes)
        self.notes.setToolTip("")
        if len(notes) <= 1:
            self.notes.setText("\n".join(notes))
            return
        room = self.notes.maximumHeight()

        def fits(lines) -> bool:
            return _reserved_height(self.notes, lines, self._width) <= room

        shown = notes[:1]
        for note in notes[1:]:
            if not fits((*shown, note)):
                break
            shown.append(note)
        if len(shown) == len(notes):
            self.notes.setText("\n".join(shown))
            return
        while True:
            marker = OVERFLOW_MARKER.format(len(notes) - len(shown))
            lines = [*shown[:-1], f"{shown[-1]} {marker}"]
            if len(shown) == 1 or fits(lines):
                break
            shown.pop()
        self.notes.setText("\n".join(lines))
        self.notes.setToolTip("\n".join(notes))

    def _show_message(self, text: str) -> None:
        """A pick prompt or result, in place of the notes."""
        self._notes = None
        self.notes.setToolTip("")
        self.notes.setText(text)

    def _update_buttons(self) -> None:
        """Grey Use Current and Aim with the last measurement's refusal, and
        Aim alone while nothing is ticked."""
        refusal = self._refusal
        ticked = any(tick.isChecked() for tick in self.ticks.values())
        self.use_current_button.setEnabled(refusal is None)
        self.use_current_button.setToolTip(refusal or USE_CURRENT_TIP)
        self.aim_button.setEnabled(refusal is None and ticked)
        self.aim_button.setToolTip(refusal or (self._aim_tip if ticked else TICK_FIRST))

    # ------------------------------------------------------------------

    def aim_now(self) -> None:
        target = self.target()
        if target.is_empty:
            return
        asked = {name: getattr(target, name) for name in self.ticked()}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            solution = self._aim(target)
        finally:
            QApplication.restoreOverrideCursor()
        if solution is None:
            return
        # The owner's slider update refreshed (and cleared) the row; show this Aim.
        notes = (*solution.notes, *_moved_notes(solution, tuple(asked)), *self._standing)
        self._aimed = _Aimed(solution, asked, notes)
        self._render()

    def use_current(self) -> None:
        now = self._now(self.kind())
        if isinstance(now, str):
            return
        self.touched = True
        values = {"saturation": round(now.saturation), "lightness": round(now.lightness)}
        if now.hue is not None:
            values["hue"] = round(now.hue) % 360
        self.set_targets(values, tick=False)
        self._drop_result()

    def take_colour(self, rgba) -> None:
        """Fill the targets from one colour: Saturation and Lightness ticked,
        Hue only when the colour has one."""
        targets = target_solve.targets_from_colour(rgba)
        if targets is None:
            self._show_message(TRANSPARENT_PICK)
            return
        self.touched = True
        self.set_targets(targets, tick=True)
        self._drop_result()
        self._show_message(PICKED)

    def _start_pick(self) -> None:
        if self.pick_button.isEnabled():
            self._show_message(PICK_PROMPT if self._picker.start() else modal_pick.GRAB_FAILED)

    def _choose(self) -> None:
        chosen = self._choose_colour()
        if chosen is not None:
            self.take_colour(chosen)


__all__ = [
    "AimRow",
    "LONGEST_NOTES",
    "MOVED_TOO_THRESHOLD",
    "NO_DOCUMENT",
    "TICK_FIRST",
    "TOGGLE_TEXT",
    "figures_text",
    "moved_note",
]
