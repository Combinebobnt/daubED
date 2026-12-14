"""Recolour Goal: describe the result ("the dark reds change colour to blue")
and the Recolour Wizard sets up the region, Quick adjust and step that get
there.

**A goal is its own dialog, not a standing part of the wizard.** OK fills the
wizard's ordinary controls, which stay editable, and the wizard can take the
fill back (Undo Goal) or reopen the goal to change it.

**The dialog holds no maths and edits nothing.** The wizard solves the goal
on the region it names (`GoalHooks.solve`, through `ops/aim.py`'s
`goal_aim`), previews the recipe as the goal would leave it and applies it on
OK. The dialog only gathers the goal and shows what the wizard reports.

**Make names the colours**: the wizard's selected region, or a group from
Regions from This Image in its choose-one form, which OK adds as a new
region where that dialog would have added it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from daubed.core import recolour_goals as goals
from daubed.core.colour_words import BLACK, DARK, FAMILIES, LIGHT, WHITE, classify
from daubed.core.recolour_regions import Region
from daubed.ops.aim import EMPTY_REGION, GoalAim
from daubed.ops.macro import short_description
from daubed.ui import modal_pick
from daubed.ui.dialog_help import install_help_button

TITLE = "Recolour Goal"

#: Make's two sources, as the buttons beside it say.
FROM_IMAGE = "From This &Image..."
SELECTED = "&Selected Region"
#: How Make reads for the wizard's selected region.
SELECTED_SUFFIX = "(selected region)"

KEEP_LIGHT = "&Light and dark"
KEEP_VIVIDNESS = "&Vividness"
GREY_TARGET_TIP = (
    "A grey has no hue to change to, so this goal aims lightness and "
    "vividness at the grey's own."
)
KEEP_ONLY_CHANGE = "Only change colour to keeps or aims light and dark and vividness."
STRENGTH_UNUSED = "This goal takes no strength."
SWATCH_TIP = "Choose the colour to change to."
PICK_TIP = "Click a colour on the canvas to change to it. Esc cancels."

#: Said under the figures when the region was edited since its goal.
EDITED_WARNING = (
    "This region was edited by hand since its goal was set up. OK puts the "
    "goal's values back over those edits."
)
#: Closes the line saying what OK sets up.
SETS_UP_TAIL = "You can edit it afterwards, or reopen this goal."

HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = "Recolour Goal"
HELP = (
    ("Make", "Which colours: the wizard's selected region, or a colour group this image "
     "holds (From This Image), which OK adds as a new region."),
    ("Change", "What should happen to them: change colour to another, darker or lighter, "
     "more vivid or muted, warmer or cooler, a shade, tint or tone, or more contrast."),
    ("To", "The colour to change to: a word, a colour you choose, or one picked from the "
     "image."),
    ("Keep", "Whether changing colour keeps the colours' own light and dark, and their "
     "vividness, or takes the new colour's."),
    ("Strength", "How far darker, lighter, warmer and the others go."),
    ("Now and After", "The colours' average hue, saturation and lightness before and after."),
    ("Preview", "Show the whole recipe's result with this goal set up."),
    ("OK", "Set up the region, Quick adjust and any step in the wizard, as one edit its "
     "Undo Goal button takes back."),
)


@dataclass(frozen=True)
class NewRegion:
    """A colour group chosen for Make: the fitted, named region OK adds, with
    its share of the image and its average colour for the swatch."""

    region: Region
    share: float
    colour: tuple[int, int, int]


@dataclass(frozen=True)
class GoalPlan:
    """What OK would do, as the wizard worked it out: the solved goal, the
    region's name after OK and the user's name for it now (either empty for
    none), its kind's title, and whether OK adds it."""

    aim: GoalAim
    name: str
    current: str
    kind: str
    new: bool


@dataclass(frozen=True)
class GoalHooks:
    """What the dialog needs from the wizard.

    `solve(make, goal)` returns a `GoalPlan` or why there is none, `make`
    being None for the selected region or a `NewRegion`. `preview(make,
    aim)` shows the recipe with `aim` set up, or the wizard's own preview for
    None. `choose_group()` returns a `NewRegion` or None. `choose_colour(rgb)`
    returns an RGBA or None; `pick` samples the canvas as the wizard's own
    Pick from Image does."""

    solve: Callable
    preview: Callable
    choose_group: Callable
    choose_colour: Callable
    pick: Callable | None
    selected_label: str


def _swatch(rgb) -> QIcon:
    size = 14
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(*rgb[:3]))
    return QIcon(pixmap)


def figures(stats) -> str:
    """"hue 2 deg, saturation 61 %, lightness 24 %"."""
    hue = "no hue" if stats.hue is None else f"hue {round(stats.hue) % 360} deg"
    return f"{hue}, saturation {round(stats.saturation)} %, lightness {round(stats.lightness)} %"


def _light_word(stats) -> str:
    """What Keep light and dark keeps, in the tick's own words."""
    _family, tier = classify(stats.hue or 0.0, stats.saturation, stats.lightness)
    if tier in (BLACK, DARK):
        return "stays dark"
    if tier in (LIGHT, WHITE):
        return "stays light"
    return "stays mid-tone"


def target_words() -> list[goals.GoalTarget]:
    """Every word To offers, family by family, darkest tier first."""
    return [goals.GoalTarget.word(family, tier)
            for family in FAMILIES for tier in goals.tiers_of(family)]


class RecolourGoalDialog(QDialog):
    """Gather one goal for the wizard. `goal` fills it in when reopening a
    goal; `edited` says the region was edited by hand since."""

    def __init__(self, parent, hooks: GoalHooks, *, goal: goals.Goal | None = None,
                 edited: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.setModal(True)
        self._hooks = hooks
        self._edited = edited
        self._reopened = goal is not None
        self._plan: GoalPlan | str | None = None
        #: Keep follows To until the user ticks one, or a reopened goal brings its own.
        self._ticks_from_target = goal is None
        #: Make: None for the wizard's selected region, else a `NewRegion`.
        self.make: NewRegion | None = None
        self._pending = QTimer(self, singleShot=True, interval=80)
        self._pending.timeout.connect(self._show_preview)

        self.make_swatch = QLabel()
        self.make_label = QLabel()
        self.make_label.setTextFormat(Qt.PlainText)
        self.from_image_button = QPushButton(FROM_IMAGE)
        self.from_image_button.setAutoDefault(False)
        self.from_image_button.clicked.connect(self.choose_group)
        self.selected_button = QPushButton(SELECTED)
        self.selected_button.setAutoDefault(False)
        self.selected_button.clicked.connect(lambda: self.set_make(None))
        make_row = QHBoxLayout()
        make_row.addWidget(self.make_swatch)
        make_row.addWidget(self.make_label, 1)
        make_row.addWidget(self.from_image_button)
        make_row.addWidget(self.selected_button)

        self.verb = QComboBox()
        self.verb.addItems(goals.VERBS)
        self.verb.currentIndexChanged.connect(lambda _i: self._changed())

        self.target = QComboBox()
        for word in target_words():
            self.target.addItem(_swatch(word.colour_rgb), word.label, word)
        self.target.setCurrentIndex(self._index_of(goals.GoalTarget.word("blues")))
        self.target.currentIndexChanged.connect(lambda _i: self._target_changed())
        self.swatch_button = QPushButton()
        self.swatch_button.setAutoDefault(False)
        self.swatch_button.setToolTip(SWATCH_TIP)
        self.swatch_button.clicked.connect(self.choose_colour)
        self.pick_button = QPushButton("Pic&k from Image")
        self.pick_button.setAutoDefault(False)
        self._picker = modal_pick.ModalColourPick(self, self._picked, hooks.pick)
        reason = self._picker.unavailable_reason
        self.pick_button.setEnabled(not reason)
        self.pick_button.setToolTip(reason or PICK_TIP)
        self.pick_button.clicked.connect(self._start_pick)
        target_row = QHBoxLayout()
        target_row.addWidget(self.target, 1)
        target_row.addWidget(self.swatch_button)
        target_row.addWidget(self.pick_button)

        self.keep_light = QCheckBox(KEEP_LIGHT)
        self.keep_vividness = QCheckBox(KEEP_VIVIDNESS)
        for box in (self.keep_light, self.keep_vividness):
            box.toggled.connect(lambda _on: self._changed())
            # `clicked`, unlike `toggled`, is the user's own click only.
            box.clicked.connect(lambda _on: self._ticked_by_hand())
        keep_row = QHBoxLayout()
        keep_row.addWidget(self.keep_light)
        keep_row.addWidget(self.keep_vividness)
        keep_row.addStretch(1)

        self.strength = QComboBox()
        self.strength.addItems(goals.STRENGTHS)
        self.strength.setCurrentText(goals.MODERATELY)
        self.strength.currentIndexChanged.connect(lambda _i: self._changed())

        form = QFormLayout()
        form.addRow("Make", make_row)
        form.addRow("&Change", self.verb)
        form.addRow("&To", target_row)
        form.addRow("Keep", keep_row)
        form.addRow("St&rength", self.strength)
        for row, buddy in ((1, self.verb), (2, self.target), (4, self.strength)):
            form.itemAt(row, QFormLayout.LabelRole).widget().setBuddy(buddy)

        self.figures = QLabel()
        self.figures.setTextFormat(Qt.PlainText)
        self.figures.setWordWrap(True)
        self.notes = QLabel()
        self.notes.setTextFormat(Qt.PlainText)
        self.notes.setWordWrap(True)
        self.sets_up = QLabel()
        self.sets_up.setTextFormat(Qt.PlainText)
        self.sets_up.setWordWrap(True)
        self.warning = QLabel(EDITED_WARNING)
        self.warning.setWordWrap(True)

        self.preview_box = QCheckBox("&Preview")
        self.preview_box.setChecked(True)
        self.preview_box.toggled.connect(lambda _on: self._pending.start(0))

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        install_help_button(
            self, self.buttons, HELP, title=TITLE,
            summary="Describe the result, and the wizard sets up the adjustments.",
            page=HELP_PAGE, find=HELP_FIND,
        )

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.figures)
        layout.addWidget(self.notes)
        layout.addWidget(self.sets_up)
        layout.addWidget(self.warning)
        layout.addStretch(1)
        layout.addWidget(self.preview_box)
        layout.addWidget(self.buttons)
        self.resize(480, 360)
        if goal is not None:
            self._fill(goal)
        self._show_make()
        self._target_changed()

    # Filling in

    def _index_of(self, target: goals.GoalTarget) -> int:
        for i in range(self.target.count()):
            if self.target.itemData(i) == target:
                return i
        return -1

    def _set_colour_target(self, rgb) -> None:
        """Show `rgb` as To's first item, replacing an earlier chosen colour."""
        target = goals.GoalTarget.colour(rgb)
        self.target.blockSignals(True)
        if self.target.count() and self.target.itemData(0).kind == goals.COLOUR:
            self.target.removeItem(0)
        self.target.insertItem(0, _swatch(target.colour_rgb), target.label, target)
        self.target.setCurrentIndex(0)
        self.target.blockSignals(False)

    def _fill(self, goal: goals.Goal) -> None:
        for widget in (self.verb, self.target, self.strength, self.keep_light,
                       self.keep_vividness):
            widget.blockSignals(True)
        self.verb.setCurrentText(goal.verb)
        self.strength.setCurrentText(goal.strength)
        if goal.target is not None:
            if goal.target.kind == goals.COLOUR:
                self._set_colour_target(goal.target.rgb)
            else:
                self.target.setCurrentIndex(self._index_of(goal.target))
        self.keep_light.setChecked(goal.keep_light)
        self.keep_vividness.setChecked(goal.keep_vividness)
        for widget in (self.verb, self.target, self.strength, self.keep_light,
                       self.keep_vividness):
            widget.blockSignals(False)

    # Make

    def set_make(self, make: NewRegion | None) -> None:
        self.make = make
        self._show_make()
        self._changed()

    def _show_make(self) -> None:
        make = self.make
        if make is None:
            self.make_label.setText(f"{self._hooks.selected_label} {SELECTED_SUFFIX}")
        else:
            self.make_label.setText(f"{make.region.label} ({make.share:.0%})")
            self.make_swatch.setPixmap(_swatch(make.colour).pixmap(14, 14))
        self.make_label.setToolTip(self.make_label.text())
        self.make_swatch.setVisible(make is not None)
        self.selected_button.setEnabled(make is not None)
        self.warning.setVisible(self._edited and make is None)

    def choose_group(self) -> bool:
        """Make a colour group this image holds. True if one was chosen."""
        chosen = self._hooks.choose_group()
        if chosen is not None:
            self.set_make(chosen)
        return chosen is not None

    # To

    def choose_colour(self) -> bool:
        chosen = self._hooks.choose_colour(self._target_value().colour_rgb)
        if chosen is not None:
            self._set_colour_target(chosen)
            self._target_changed()
        return chosen is not None

    def _start_pick(self) -> None:
        if not self._picker.start():
            self.notes.setText(modal_pick.GRAB_FAILED)

    def _picked(self, rgba) -> None:
        self._set_colour_target(tuple(int(c) for c in rgba[:3]))
        self._target_changed()

    def _target_value(self) -> goals.GoalTarget:
        return self.target.currentData()

    def _target_changed(self) -> None:
        target = self._target_value()
        self.swatch_button.setIcon(_swatch(target.colour_rgb))
        if self._ticks_from_target:
            light, vividness = goals.keep_defaults(target)
            for box, on in ((self.keep_light, light), (self.keep_vividness, vividness)):
                box.blockSignals(True)
                box.setChecked(on)
                box.blockSignals(False)
        self._changed()

    def _ticked_by_hand(self) -> None:
        # From here on To no longer resets what the user chose.
        self._ticks_from_target = False

    # The goal

    def goal(self) -> goals.Goal:
        """The goal as the dialog stands."""
        verb = self.verb.currentText()
        target = self._target_value() if verb in goals.TARGET_VERBS else None
        keeps = ((self.keep_light.isChecked(), self.keep_vividness.isChecked())
                 if verb == goals.CHANGE_COLOUR and not target.is_grey else (None, None))
        return goals.Goal(verb, target, *keeps, strength=self.strength.currentText())

    @property
    def plan(self) -> GoalPlan | str | None:
        """What OK would do, or why it can do nothing."""
        return self._plan

    def _sync_controls(self) -> None:
        verb = self.verb.currentText()
        uses_target = verb in goals.TARGET_VERBS
        for widget in (self.target, self.swatch_button):
            widget.setEnabled(uses_target)
        self.pick_button.setEnabled(uses_target and not self._picker.unavailable_reason)
        grey = uses_target and self._target_value().is_grey
        keeps = verb == goals.CHANGE_COLOUR and not grey
        tip = "" if keeps else (GREY_TARGET_TIP if grey and verb == goals.CHANGE_COLOUR
                                else KEEP_ONLY_CHANGE)
        for box in (self.keep_light, self.keep_vividness):
            box.setEnabled(keeps)
            box.setToolTip(tip)
        self.strength.setEnabled(verb in goals.STRENGTH_VERBS)
        self.strength.setToolTip("" if self.strength.isEnabled() else STRENGTH_UNUSED)

    def _changed(self) -> None:
        self._sync_controls()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._plan = self._hooks.solve(self.make, self.goal())
        finally:
            QApplication.restoreOverrideCursor()
        self._show_plan()
        self._pending.start()

    def _show_plan(self) -> None:
        plan = self._plan
        ok = self.buttons.button(QDialogButtonBox.Ok)
        light_text = KEEP_LIGHT
        if isinstance(plan, str):
            self.figures.setText(plan)
            self.notes.setText("")
            self.sets_up.setText("")
            ok.setEnabled(False)
            ok.setToolTip(plan)
        else:
            aim = plan.aim
            self.figures.setText(f"Now: {figures(aim.before)}.\nAfter: {figures(aim.after)}.")
            self.notes.setText(" ".join(aim.notes))
            empty = EMPTY_REGION in aim.notes
            self.sets_up.setText("" if empty else self._sets_up_words(plan))
            ok.setEnabled(not empty)
            ok.setToolTip(EMPTY_REGION if empty else "")
            light_text = f"{KEEP_LIGHT} ({_light_word(aim.before)})"
        self.keep_light.setText(light_text)

    def _sets_up_words(self, plan: GoalPlan) -> str:
        aim = plan.aim
        kind = plan.kind.lower()
        if plan.new:
            parts = [f'a {kind} region named "{plan.name}"']
        elif not plan.current:
            parts = [f'the {kind} region' + (f', named "{plan.name}"' if plan.name else "")]
        elif plan.name != plan.current:
            parts = [f'the region "{plan.current}", renamed "{plan.name}"']
        else:
            parts = [f'the region "{plan.current}"']
        quick = [f"{knob.capitalize()} {getattr(aim.quick, knob)}"
                 for knob in ("hue", "saturation", "lightness", "brightness", "contrast")
                 if getattr(aim.quick, knob)]
        if quick:
            parts.append("Quick adjust " + ", ".join(quick))
        if aim.step is not None:
            parts.append(f"a {short_description(aim.step, refusal=False)} step first")
        joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        return f"Sets up in the wizard: {joined}. {SETS_UP_TAIL}"

    def _show_preview(self) -> None:
        plan = self._plan
        aim = plan.aim if self.preview_box.isChecked() and isinstance(plan, GoalPlan) else None
        self._hooks.preview(self.make, aim)

    def done(self, result) -> None:
        self._pending.stop()
        self._picker.cancel()
        super().done(result)


__all__ = [
    "GoalHooks", "GoalPlan", "NewRegion", "RecolourGoalDialog", "figures", "target_words",
]
