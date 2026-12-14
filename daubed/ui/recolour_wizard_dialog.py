"""The Recolour Wizard: an ordered recipe of colour regions, previewed on stand-ins.

**A step list, not tabs.** A recolour is order-dependent (Levels before
Gradient Map is not Gradient Map before Levels) and may use one adjustment
twice, neither of which a fixed tab per adjustment can express. Each row opens
that adjustment's own dialog unchanged, so its presets, histogram and preview
work as they do from the menu.

**Nothing here touches the document.** The chain runs on stand-ins kept by
`ops/recolour_chain.py`'s `RegionRunner`, and the canvas shows the result as a
preview. The window commits the accepted recipe on each target image.

**A step's dialog sees the state before that step**, so its histogram and
preview read what the step will really apply to. While it is open the canvas
shows that step's preview over the earlier steps' result; the later steps
are left out, since rerunning them on every drag would be a full-resolution
replay per event, and the row says so.

**A goal fills the ordinary controls and stays open to change.** The Recolour
Goal dialog's OK sets a region's Quick values and puts the goal's step first,
as one edit Undo takes back. The region keeps a record of the goal beside its
row (never on `Region`, which saved recipes and recordings compare by value),
holding the Quick values from before it and its step by identity, so a
changed goal starts again from there and replaces its own step wherever the
user moved it, rather than stacking a second effect. The record travels in the
draft, so it lasts as long as the window remembers the recipe, and is gone
with its row when a recipe is loaded.

Modal, like every parameter dialog.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
)

from daubed.core import target_solve
from daubed.core.colour_words import name_of
from daubed.core.flatten import flatten_indices
from daubed.core.palette_ops import ANY_BAND, HueRangeBounds, index_counts
from daubed.core.preview import WindowPreview, rebased, state_preview
from daubed.core.recolour_goals import Goal, describe, region_name
from daubed.core.recolour_regions import (
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_TITLES,
    KIND_WHOLE,
    KINDS,
    Quick,
    Recipe,
    Region,
)
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.aim import EMPTY_REGION, goal_aim, quick_aim, quick_now, quick_region
from daubed.ops.macro import MacroStep, describe_step, prepare, short_description, step_from
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.ops.recolour_chain import (
    TITLE,
    RegionRunner,
    as_macro,
    as_recipe,
    blend_entries,
    compile_steps,
    eligible_names,
    plain_chain,
    quick_steps,
    scratch,
    step_refusal,
)
from daubed.ui import prompts
from daubed.ui.dialog_help import install_help_button, plain_title
from daubed.ui.recolour_goal_dialog import GoalHooks, GoalPlan, NewRegion, RecolourGoalDialog
from daubed.ui.recolour_recipe_row import RecipeRow
from daubed.ui.recolour_region_panel import QuickAimHooks, RegionPanel
from daubed.ui.recolour_region_picker import RegionPicker

#: The row suffixes for a step's outcome on the stand-in.
NO_CHANGE = "no change"
NOT_RUN = "not run: an earlier step refused"
EDITING = "later steps hidden while editing"
DISABLED = "off"

#: Why OK is greyed with nothing to apply.
NOTHING_TO_APPLY = "Add a step, or tick one, to apply."

#: Why the Aim window has nothing to aim.
AIM_OFF = "This region is off. Tick it to aim it."
AIM_EMPTY = "This region reaches no visible colour, so there is nothing to aim."
AIM_NOT_RUN = "An earlier region refused, so this one has no colours to measure."
#: Shown with every reading when the region has steps of its own.
AIM_STEPS_NOTE = "The steps below Quick adjust run after it and are not part of the aim."

GOAL_BUTTON = "&Goal..."
GOAL_TIP = "Describe the result, and the wizard sets up the adjustments that get there."
#: A goal-made region's second line, and the mark once it was edited since.
GOAL_LINE = "Goal: {}"
EDITED_SINCE = " (edited since)"
#: The widest the Undo button grows before its label is shortened.
UNDO_WIDTH = 240

#: The help book page and the bold introduction its link jumps to.
HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = f"Adjustments > Colour > {TITLE}"

HELP = (
    ("Regions", "Regions match colours on the starting image. Where they overlap, their "
     "adjustments run in list order. Everything else takes the remainder."),
    ("From This Image", "In the region list's Add menu: list the colour groups this image "
     "holds and add the ones you tick as regions, each fitted to its colours and named "
     "after them."),
    ("Goal", "Describe the result for the selected region, or for a colour group this "
     "image holds, and the wizard sets up the region, Quick adjust and any step that get "
     "there. On a region a goal set up, Goal reopens it to change it."),
    ("Undo", "Take back the last goal, or the last regions added from the image, as they "
     "were set up."),
    ("Quick adjust", "Shift Hue, Saturation and Lightness, then Brightness and Contrast, "
     "before the selected region's other steps."),
    ("Aim at a Target", "Choose the hue, saturation or lightness the region should end up "
     "with, or pick it from the image, and Aim sets Quick adjust's Hue, Saturation and "
     "Lightness to get it there, soft edges included."),
    ("Steps", "The adjustments to apply, top first. Untick a step to leave it out "
     "without losing its values. Each row shows the values it will run with."),
    ("Add", "Add a colour or tone adjustment to the end of the list and set its values."),
    ("Edit", "Open the selected step's own dialog. It shows the image as the earlier "
     "steps leave it. Double-clicking a step does the same."),
    ("Remove", "Take the selected step out of the list."),
    ("Move Up / Move Down", "Change where the selected step runs in the chain."),
    ("Steps from a Macro", "Append a saved macro's steps to this region. A macro holding "
     "anything but colour and tone adjustments cannot be loaded here."),
    ("Save as Macro", "Save the ticked steps as a new macro, to run again later."),
    ("Recipes", "Save or load the regions and their adjustments to reuse on another image."),
    ("Preview", "Show the recipe's result. Show selected region outlines its reach."),
)


@dataclass(frozen=True)
class AppliedGoal:
    """A goal the wizard set up on a region: the goal, the Quick values and
    step it set, and the Quick values before it, which a changed goal starts
    from again so it replaces this one rather than adding to it."""

    goal: Goal
    quick: Quick
    step: MacroStep | None
    base: Quick


@dataclass(frozen=True)
class RegionExtras:
    """What the window keeps about a region beyond the recipe: whether the
    wizard gave it its name, so a later pick may rename it, and the goal set
    up on it with its step's place in the region's full step list (None once
    the user removed the step). Never on `Region`, which a saved recipe and a
    recording compare by value."""

    auto_named: bool = False
    goal: AppliedGoal | None = None
    goal_step: int | None = None


@dataclass(frozen=True)
class WizardDraft:
    """The window also remembers unticked steps, which the runnable recipe
    omits, and each region's extras. A draft with fewer extras than regions
    (one built before they existed) reads the rest as the default."""

    recipe: Recipe
    checked: tuple[tuple[bool, ...], ...]
    selected: int
    extras: tuple[RegionExtras, ...] = ()


@dataclass(frozen=True)
class _Fill:
    """One edit the wizard made for the user, as Undo takes it back: the
    draft before it, and the draft straight after, to tell whether the user
    has edited by hand since."""

    action: str
    before: WizardDraft
    after: WizardDraft


def _edits(draft: WizardDraft) -> WizardDraft:
    # Selecting another region is not an edit.
    return replace(draft, selected=0)


@dataclass
class _RegionRows:
    criterion: Region
    rows: list
    auto_named: bool = False
    goal: AppliedGoal | None = None
    #: The `[step, checked]` row the goal added, found by identity wherever
    #: the user moved it; None when it added none.
    goal_row: list | None = None

    def region(self, *, all_rows=False):
        return replace(self.criterion, steps=tuple(s for s, on in self.rows if on or all_rows))

    def goal_step_index(self) -> int | None:
        return next((i for i, row in enumerate(self.rows) if row is self.goal_row), None)

    def goal_edited(self) -> bool:
        """Whether Quick or the goal's step no longer hold what the goal set,
        or the step was moved from first, unticked or removed."""
        goal = self.goal
        if goal is None:
            return False
        if self.criterion.quick != goal.quick:
            return True
        if goal.step is None:
            return False
        row = self.goal_row
        return (self.goal_step_index() != 0 or not row[1] or row[0] != goal.step)

    def without_goal(self) -> _RegionRows:
        """A copy with the goal taken back: Quick as it was before the goal,
        its step out, every other row the same object."""
        if self.goal is None:
            return replace(self, rows=list(self.rows))
        criterion = replace(self.criterion, quick=self.goal.base)
        rows = [row for row in self.rows if row is not self.goal_row]
        return replace(self, criterion=criterion, rows=rows, goal=None, goal_row=None)


def _summary(region):
    if region.kind == KIND_INDICES:
        return f"Indices {region.first_index} to {region.last_index}"
    if region.kind == KIND_REST:
        return "What the other regions leave"
    if region.kind == KIND_WHOLE:
        return "Every pixel"
    hue = region.hue
    parts = ["Any hue" if hue is None else f"Hue {hue.core_start:g} to {hue.core_end:g}"]
    for name in ("saturation", "lightness"):
        band = getattr(region, name)
        if band != ANY_BAND:
            parts.append(f"{name} {band.low:g} to {band.high:g} %")
    return ", ".join(parts)


class RecolourWizardDialog(QDialog):
    """Edit regions against the active document without writing to it."""

    def __init__(self, window, document, recipe=None, *, operations=OPERATIONS) -> None:
        super().__init__(window)
        self._window = window
        self._document = document
        self._operations = operations
        self._runner = RegionRunner(document, operations=operations)
        #: `(key, QuickRegion)` of the last region aimed, `key` compared by identity.
        self._aim_cache = None
        #: `((make, selected), QuickRegion or reason)` while the goal dialog is open.
        self._goal_region = None
        #: The image's colours, gathered on the first pick: the window is modal.
        self._samples = None
        #: What Undo takes back, last on top. Snapshots of `draft()`, never of
        #: `recipe()`, which leaves out unticked steps.
        self._fills: list[_Fill] = []
        self._read_recipe(recipe or as_recipe(()))
        self._pending = QTimer(self, singleShot=True, interval=80)
        self._pending.timeout.connect(self._refresh)
        self._editing: int | None = None
        self.setWindowTitle(TITLE)
        self.setModal(True)

        self.step_list = QListWidget()
        self.step_list.setWordWrap(True)
        self.step_list.currentRowChanged.connect(self._update_buttons)
        self.step_list.itemChanged.connect(self._on_item_changed)
        self.step_list.itemDoubleClicked.connect(lambda _item: self.edit_selected())

        self.add_button = QPushButton("A&dd")
        self.add_menu = QMenu(self.add_button)
        for name in eligible_names(operations):
            cls = operations[name]
            action = self.add_menu.addAction(plain_title(cls.title, name))
            action.setData(name)
            action.triggered.connect(lambda _checked=False, n=name: self.add_step(n))
        self.add_button.setMenu(self.add_menu)
        self.edit_button = QPushButton("&Edit...")
        self.edit_button.clicked.connect(self.edit_selected)
        self.remove_button = QPushButton("Remo&ve")
        self.remove_button.clicked.connect(self.remove_selected)
        self.up_button = QPushButton("Move Up")
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button = QPushButton("Move D&own")
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        self.add_menu.addSeparator()
        self.load_menu = self.add_menu.addMenu("Steps from a Macro")
        self.load_menu.aboutToShow.connect(self._fill_load_menu)
        step_buttons = QHBoxLayout()
        for button in (
            self.add_button, self.edit_button, self.remove_button,
            self.up_button, self.down_button,
        ):
            step_buttons.addWidget(button)

        self.recipe_row = RecipeRow(window, self.recipe, self.load_recipe, self.save_as_macro, self)
        hooks = QuickAimHooks(
            self._aim_figures, self._aim_at, self._aim_region_name, self._aim_standing_note,
            self._aim_closed,
        )
        self.region_panel = RegionPanel(
            document, window._pick_document_colour, self, aim=hooks, samples=self._colour_samples
        )
        self.region_panel.regionChanged.connect(self._criterion_changed)
        self.region_panel.picked.connect(self._name_picked)
        self.panel_box = QGroupBox()
        panel = QVBoxLayout(self.panel_box)
        panel.addWidget(self.region_panel)
        panel.addWidget(QLabel("Then these steps, top first:"))
        self.step_list.setFixedHeight(3 * (self.fontMetrics().height() + 4) + 6)
        panel.addWidget(self.step_list)
        panel.addLayout(step_buttons)
        panel.addStretch(1)

        columns = QHBoxLayout()
        columns.addLayout(self._region_column(), 2)
        columns.addWidget(self.panel_box, 5)

        self.preview_box = QCheckBox("&Preview")
        self.preview_box.setChecked(True)
        self.preview_box.toggled.connect(lambda _on: self._show_preview())
        self.show_box = QCheckBox("Sho&w selected region")
        self.show_box.setToolTip("Outline the selected region's reach on the starting image.")
        self.show_box.toggled.connect(self._show_region)
        self.undo_button = QPushButton()
        self.undo_button.clicked.connect(self.undo_fill)
        self.undo_button.setVisible(False)
        self.status = QLabel()
        # Reasons quote addon titles, so no markup guessing.
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        # Room for the Undo button from the start, so showing it never grows the window.
        self.status.setMinimumHeight(self.undo_button.sizeHint().height())

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.help_button = install_help_button(
            self, self.buttons, HELP, title=TITLE,
            summary="Recolour parts of the image picked out by colour, as one undo step.",
            page=HELP_PAGE, find=HELP_FIND,
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self.recipe_row)
        layout.addLayout(columns, 1)
        shows = QHBoxLayout()
        shows.addWidget(self.preview_box)
        shows.addWidget(self.show_box)
        shows.addWidget(self.undo_button)
        shows.addWidget(self.status, 1)
        layout.addLayout(shows)
        layout.addWidget(self.buttons)
        self.resize(740, 607)
        self._positioned = False
        self.region_panel.set_region(self._current.criterion)
        self._refresh()

    def _region_column(self):
        self.region_list = QListWidget()
        self.region_list.setTextElideMode(Qt.ElideRight)
        self.region_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.region_list.setMinimumWidth(215)
        self.region_list.currentRowChanged.connect(self.select_region)
        self.region_list.itemChanged.connect(self._region_checked)
        add = QPushButton("&Add")
        self.region_menu = QMenu(add)
        for kind in KINDS:
            action = self.region_menu.addAction(KIND_TITLES[kind])
            action.setData(kind)
            action.triggered.connect(lambda _on=False, k=kind: self.add_region(k))
        self.region_menu.addSeparator()
        self.from_image_action = self.region_menu.addAction("From This Image...")
        self.from_image_action.triggered.connect(lambda _on=False: self.open_region_picker())
        add.setMenu(self.region_menu)
        rename = QPushButton("Re&name...")
        rename.clicked.connect(self.rename_region)
        self.remove_region_button = QPushButton("&Remove")
        self.remove_region_button.clicked.connect(self.remove_region)
        self.region_up = QPushButton("Move &Up")
        self.region_up.clicked.connect(lambda: self.move_region(-1))
        self.region_down = QPushButton("Move Down")
        self.region_down.clicked.connect(lambda: self.move_region(1))
        self.goal_button = QPushButton(GOAL_BUTTON)
        self.goal_button.setToolTip(GOAL_TIP)
        self.goal_button.clicked.connect(self.open_goal)
        buttons = QGridLayout()
        for i, button in enumerate((add, rename, self.remove_region_button,
                                    self.region_up, self.region_down, self.goal_button)):
            buttons.addWidget(button, *divmod(i, 3))
        column = QVBoxLayout()
        column.addWidget(QLabel("Regions, applied top first:"))
        column.addWidget(self.region_list, 1)
        column.addLayout(buttons)
        return column

    def _read_recipe(self, value):
        draft = value if isinstance(value, WizardDraft) else None
        self._source = draft.recipe if draft else value
        self._regions = []
        for i, region in enumerate(self._source.regions):
            on = draft.checked[i] if draft else (True,) * len(region.steps)
            rows = [[s, checked] for s, checked in zip(region.steps, on, strict=True)]
            extras = draft.extras[i] if draft and i < len(draft.extras) else RegionExtras()
            step = extras.goal_step
            goal_row = rows[step] if extras.goal and step is not None and step < len(rows) else None
            self._regions.append(_RegionRows(
                replace(region, steps=()), rows, auto_named=extras.auto_named,
                goal=extras.goal, goal_row=goal_row,
            ))
        self._selected = draft.selected if draft else 0

    @property
    def _current(self):
        return self._regions[self._selected]

    @property
    def _rows(self):
        return self._current.rows

    def recipe(self):
        return replace(self._source, regions=tuple(r.region() for r in self._regions))

    def saved_recipe(self):
        """The saved recipe `recipe()` is unchanged from, or None: what a recording copies."""
        return self.recipe_row.saved_recipe(self.recipe())

    def draft(self):
        full = replace(self._source, regions=tuple(r.region(all_rows=True) for r in self._regions))
        return WizardDraft(full, tuple(tuple(on for _, on in r.rows) for r in self._regions),
                           self._selected,
                           tuple(RegionExtras(r.auto_named, r.goal, r.goal_step_index())
                                 for r in self._regions))

    def load_recipe(self, recipe):
        self._read_recipe(recipe)
        # What Undo would restore belongs to a recipe that is gone.
        self._fills.clear()
        self._sync_undo()
        self._select_current()

    # Filling the wizard, and taking it back

    def add_regions(self, regions, *, rest: bool = False) -> int:
        """Add `regions` (named, as the wizard named them) above an
        Everything else region when the recipe has one, else at the end,
        plus Everything else when `rest` and the recipe has none, as one
        edit Undo takes back. Selects the first added. How many were added."""
        added = [_RegionRows(replace(r, steps=()), [], auto_named=True) for r in regions]
        has_rest = any(r.criterion.kind == KIND_REST for r in self._regions)
        if rest and not has_rest:
            added.append(_RegionRows(Region(KIND_REST), []))
        if not added:
            return 0
        before = self.draft()
        at = self._rest_index()
        self._regions[at:at] = added
        self._selected = at
        self._select_current()
        count = len(added)
        self._push_fill(f"Add {count} Region" + ("" if count == 1 else "s"), before)
        return count

    def _push_fill(self, action: str, before: WizardDraft) -> None:
        self._fills.append(_Fill(action, before, self.draft()))
        self._sync_undo()

    def undo_fill(self) -> bool:
        """Put the wizard back as it was before its last fill, asking first
        when the user has edited by hand since. True if it did."""
        if not self._fills:
            return False
        fill = self._fills[-1]
        if _edits(self.draft()) != _edits(fill.after) and not prompts.confirm_undo_over_edits(
            self, fill.action
        ):
            return False
        self._fills.pop()
        self._read_recipe(fill.before)
        self._sync_undo()
        self._select_current()
        return True

    def _sync_undo(self) -> None:
        if self._fills:
            # A goal's region name can be long; the full label goes on the tooltip.
            text = f"Undo {self._fills[-1].action}"
            metrics = self.undo_button.fontMetrics()
            self.undo_button.setText(metrics.elidedText(text, Qt.ElideRight, UNDO_WIDTH))
            self.undo_button.setToolTip(text)
        self.undo_button.setVisible(bool(self._fills))

    def _region_picker(self, *, choose_one=False) -> RegionPicker:
        palette = self._document.palette
        return RegionPicker(
            self, self._colour_samples(),
            palette=palette,
            counts=index_counts(self._document) if palette is not None else None,
            reach=self._runner.reach_of,
            outline=self.outline,
            has_rest=any(r.criterion.kind == KIND_REST for r in self._regions),
            choose_one=choose_one,
        )

    def open_region_picker(self) -> bool:
        """Open Regions from This Image and add what it returns. True if
        any region was added."""
        picker = self._region_picker()
        try:
            accepted = picker.exec_() == QDialog.Accepted
            regions, rest = (picker.regions(), picker.add_rest) if accepted else ((), False)
        finally:
            picker.deleteLater()
            # Back to what Show selected region says.
            self._show_region()
        return accepted and self.add_regions(regions, rest=rest) > 0

    # Goals

    def _rest_index(self) -> int:
        """Where a new region goes: above Everything else, else at the end."""
        return next((i for i, r in enumerate(self._regions) if r.criterion.kind == KIND_REST),
                    len(self._regions))

    def _goal_rows(self, make):
        """`(regions, index)`: copies of the region rows with the region `make`
        names (None for the selected one, else a `NewRegion` to add) at
        `index` and its goal taken back. The wizard's own rows are untouched,
        so a goal can be solved and previewed before OK."""
        regions = [replace(r, rows=list(r.rows)) for r in self._regions]
        if make is None:
            index = self._selected
            regions[index] = self._regions[index].without_goal()
        else:
            index = self._rest_index()
            regions.insert(index, _RegionRows(replace(make.region, steps=()), [],
                                              auto_named=True))
        return regions, index

    def _recipe_of(self, regions) -> Recipe:
        return replace(self._source, regions=tuple(r.region() for r in regions))

    @staticmethod
    def _set_up(row: _RegionRows, aim) -> None:
        """Put a solved goal's Quick values and step (first, ticked) on `row`."""
        row.criterion = replace(row.criterion, quick=aim.quick)
        row.goal_row = None
        if aim.step is not None:
            row.goal_row = [aim.step, True]
            row.rows.insert(0, row.goal_row)

    def solve_goal(self, make, goal: Goal) -> GoalPlan | str:
        """What OK in the goal dialog would set up for `goal` on the region
        `make` names, or why nothing can be. Solved from the region's Quick
        values before any earlier goal, so a changed goal replaces it."""
        if self._pending.isActive():
            self._refresh()
        regions, index = self._goal_rows(make)
        row = regions[index]
        key = (make, self._selected)
        cached = self._goal_region
        if cached is None or cached[0] != key:
            # The colours only depend on the regions above, never on the goal.
            self._runner.run(self._recipe_of(regions))
            cached = (key, self._quick_region(index, row.criterion, cache=False))
            self._goal_region = cached
        region = cached[1]
        if isinstance(region, str):
            return region
        aim = goal_aim(region, row.criterion.quick, goal)
        own = row.criterion.name.strip()
        name = region_name(goal, aim.before, aim.after) if self._goal_names(row) else own
        return GoalPlan(aim, name, "" if make is not None else own,
                        KIND_TITLES[row.criterion.kind], make is not None)

    @staticmethod
    def _goal_names(row: _RegionRows) -> bool:
        """Whether a goal names `row`: one the user has not named, picked out
        by colour. A Whole image or Everything else region reaches far more
        than its average colour says, so it keeps its own title."""
        return (row.criterion.kind in (KIND_COLOUR, KIND_INDICES)
                and (row.auto_named or not row.criterion.name.strip()))

    def preview_goal(self, make, aim) -> None:
        """Show the recipe with `aim` set up on the region `make` names, or
        the wizard's own preview for None."""
        if aim is None:
            self._runner.run(self.recipe())
            self._show_preview()
            return
        regions, index = self._goal_rows(make)
        self._set_up(regions[index], aim)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._runner.run(self._recipe_of(regions))
        finally:
            QApplication.restoreOverrideCursor()
        self._window._set_operation_preview(state_preview(self._runner.final()))

    def apply_goal(self, make, goal: Goal) -> bool:
        """Set `goal` up on the region `make` names, replacing any goal set
        up there before, as one edit Undo takes back. True if it did."""
        plan = self.solve_goal(make, goal)
        if isinstance(plan, str) or EMPTY_REGION in plan.aim.notes:
            return False
        before = self.draft()
        regions, index = self._goal_rows(make)
        row = regions[index]
        base = row.criterion.quick
        if self._goal_names(row):
            row.criterion = replace(row.criterion, name=plan.name)
            row.auto_named = True
        self._set_up(row, plan.aim)
        row.goal = AppliedGoal(goal, plan.aim.quick, plan.aim.step, base)
        self._regions = regions
        self._selected = index
        # The rows above may change before the next goal; measure afresh then.
        self._goal_region = None
        self._select_current()
        self._push_fill(f"Goal: {row.criterion.label}", before)
        return True

    def make_goal_dialog(self) -> RecolourGoalDialog:
        """The goal dialog for the selected region, filled in when a goal
        was set up there; built, which solves it once, but not shown."""
        if self._pending.isActive():
            self._refresh()
        row = self._current
        hooks = GoalHooks(
            self.solve_goal, self.preview_goal, self._choose_goal_group,
            self._choose_goal_colour, self._window._pick_document_colour,
            row.criterion.label,
        )
        return RecolourGoalDialog(self, hooks, goal=row.goal.goal if row.goal else None,
                                  edited=row.goal_edited())

    def open_goal(self) -> bool:
        """Open the goal dialog and set up what it is OK'd with. True if a
        goal was set up."""
        applied = False
        dialog = self.make_goal_dialog()
        try:
            if dialog.exec_() == QDialog.Accepted:
                applied = self.apply_goal(dialog.make, dialog.goal())
        finally:
            dialog.deleteLater()
            self._goal_region = None
            if not applied:
                # Back from the dialog's trial runs to the wizard's own recipe.
                self._refresh()
        return applied

    def _choose_goal_group(self) -> NewRegion | None:
        picker = self._region_picker(choose_one=True)
        try:
            candidate = picker.chosen() if picker.exec_() == QDialog.Accepted else None
            if candidate is None:
                return None
            return NewRegion(picker.region_of(candidate), candidate.share,
                             candidate.node.colour)
        finally:
            picker.deleteLater()
            # The wizard's own outline belongs to a run the goal dialog has replaced.
            self.outline(None)

    def _choose_goal_colour(self, rgb):
        return self._window._ask_for_colour((*rgb[:3], 255), "Change colour to")

    def _select_current(self):
        self.region_panel.set_region(self._current.criterion)
        self._refresh(select=0)

    def select_region(self, row):
        if 0 <= row < len(self._regions) and row != self._selected:
            self._selected = row
            self._select_current()

    def add_region(self, kind):
        if kind == KIND_INDICES and self._document.palette is None:
            return
        if kind == KIND_REST and any(r.criterion.kind == kind for r in self._regions):
            return
        hue = HueRangeBounds(345, 15, 15, 15) if kind == KIND_COLOUR else None
        region = Region(kind, hue=hue)
        self._regions.append(_RegionRows(region, []))
        self.select_region(len(self._regions) - 1)

    def remove_region(self):
        if len(self._regions) > 1:
            del self._regions[self._selected]
            self._selected = min(self._selected, len(self._regions) - 1)
            self._select_current()

    def move_region(self, delta):
        target = self._selected + delta
        if 0 <= target < len(self._regions):
            self._regions.insert(target, self._regions.pop(self._selected))
            self._selected = target
            self._select_current()

    def rename_region(self):
        name, ok = QInputDialog.getText(
            self, "Rename region", "Name:", text=self._current.criterion.label
        )
        if ok:
            self._current.criterion = replace(self._current.criterion, name=name.strip())
            self._current.auto_named = False
            self._select_current()

    def _region_checked(self, item):
        row = self._regions[self.region_list.row(item)]
        row.criterion = replace(row.criterion, enabled=item.checkState() == Qt.Checked)
        self._pending.start(0)

    def _criterion_changed(self, region):
        # The panel edits criteria and quick values, not the row's name or checkbox.
        old = self._current.criterion
        self._current.criterion = replace(region, steps=(), enabled=old.enabled, name=old.name)
        self._pending.start(80)

    def _colour_samples(self):
        if self._samples is None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._samples = target_solve.gather(self._document)
            finally:
                QApplication.restoreOverrideCursor()
        return self._samples

    def _name_picked(self, rgb):
        """Name the region after the colours a pick fitted it to ("Dark
        reds"), unless the user named it."""
        row = self._current
        if row.auto_named or not row.criterion.name.strip():
            row.criterion = replace(row.criterion, name=name_of(rgb))
            row.auto_named = True
            self.region_panel.set_region(row.criterion)
            self._fill_regions()

    def _fill_regions(self):
        self.region_list.blockSignals(True)
        self.region_list.clear()
        for row, result in zip(self._regions, self._runner.results):
            region = row.criterion
            suffix = DISABLED if not region.enabled else (result.skipped if result else NOT_RUN)
            title = region.label + (f"  [{suffix}]" if suffix else "")
            second = _summary(region)
            tip = f"{title}\n{second}"
            if row.goal is not None:
                # The goal says more than the criterion; the tooltip keeps both.
                second = GOAL_LINE.format(describe(row.goal.goal))
                second += EDITED_SINCE if row.goal_edited() else ""
                tip += f"\n{second}"
            item = QListWidgetItem(f"{title}\n{second}")
            item.setToolTip(tip)
            item.setCheckState(Qt.Checked if region.enabled else Qt.Unchecked)
            self.region_list.addItem(item)
        self.region_list.setCurrentRow(self._selected)
        self.region_list.blockSignals(False)
        self.region_up.setEnabled(self._selected > 0)
        self.region_down.setEnabled(self._selected + 1 < len(self._regions))
        self.remove_region_button.setEnabled(len(self._regions) > 1)
        for action in self.region_menu.actions():
            if action.data() == KIND_REST:
                action.setEnabled(not any(r.criterion.kind == KIND_REST for r in self._regions))
            elif action.data() == KIND_INDICES:
                action.setEnabled(self._document.palette is not None)
        region = self._current.criterion
        title = KIND_TITLES[region.kind]
        self.panel_box.setTitle(title if title == region.label else f"{region.label} ({title})")
        self.show_box.setEnabled(region.enabled and region.kind != KIND_WHOLE)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._positioned:
            self._positioned = True
            area = self.screen().availableGeometry()
            parent = self._window.frameGeometry()
            frame = self.frameGeometry()
            x = min(parent.right(), area.right()) - frame.width() + 1
            y = min(parent.center().y() - frame.height() // 2, area.bottom() - frame.height() + 1)
            self.move(max(area.left(), x), max(area.top(), y))

    def done(self, result):
        if result == QDialog.Accepted and self._pending.isActive():
            self._refresh()
        if result == QDialog.Accepted and not self.buttons.button(QDialogButtonBox.Ok).isEnabled():
            return
        self._pending.stop()
        self._window.canvas.set_selection_preview(None)
        self._window._set_operation_preview(None)
        super().done(result)

    # Results

    def rows(self) -> list[tuple[MacroStep, bool]]:
        """Every row as `(step, enabled)`, in order."""
        return [(step, enabled) for step, enabled in self._rows]

    def enabled_steps(self) -> tuple[MacroStep, ...]:
        """The ticked rows' steps, in order: what OK applies."""
        return tuple(step for step, enabled in self._rows if enabled)

    @property
    def runner(self) -> RegionRunner:
        return self._runner

    # Editing the list

    def add_step(self, name: str, *, edit: bool = True) -> bool:
        """Append `name` with the values its menu row would open with, then
        open its dialog when it has one. A cancelled dialog drops the new
        row again. True if a row was added."""
        remembered = self._window._operation(name).options
        self._rows.append([step_from(name, remembered, {}, self._operations), True])
        row = len(self._rows) - 1
        added = True
        if edit and self._has_dialog(name):
            # No rerun first: the dialog only needs the steps before it.
            added = self.edit_row(row, refresh=False)
            if not added:
                del self._rows[row]
        self._refresh(select=row if added else row - 1)
        return added

    def remove_selected(self) -> None:
        row = self.step_list.currentRow()
        if 0 <= row < len(self._rows):
            del self._rows[row]
            self._refresh(select=min(row, len(self._rows) - 1))

    def move_selected(self, delta: int) -> None:
        row = self.step_list.currentRow()
        target = row + delta
        if 0 <= row < len(self._rows) and 0 <= target < len(self._rows):
            self._rows[row], self._rows[target] = self._rows[target], self._rows[row]
            self._refresh(select=target)

    def set_enabled(self, row: int, enabled: bool) -> None:
        self._rows[row][1] = bool(enabled)
        self._refresh(select=row)

    def load_macro(self, macro) -> bool:
        """Append `macro`'s steps to the selected region, every one ticked. False,
        with the first offending step named, when any is not a colour or tone
        adjustment."""
        reason = self.macro_refusal(macro)
        if reason:
            self.status.setText(reason)
            return False
        first = len(self._rows)
        self._rows.extend([step, True] for step in macro.steps)
        self._refresh(select=first)
        return True

    def macro_refusal(self, macro) -> str:
        for index, step in enumerate(macro.steps):
            reason = step_refusal(step, self._operations)
            if reason:
                return f"Step {index + 1}: {reason}"
        return ""

    def save_as_macro(self):
        recipe = self.recipe()
        steps = plain_chain(recipe)
        if len(recipe.regions) != 1 or not steps:
            return None
        return self._window.save_steps_as_macro(steps, self)

    def _fill_load_menu(self) -> None:
        self.load_menu.clear()
        macros = self._window.macros
        if not macros:
            self.load_menu.addAction("No saved macros").setEnabled(False)
        for macro in macros:
            reason = self.macro_refusal(macro)
            action = self.load_menu.addAction(macro.title)
            action.setEnabled(not reason)
            action.setStatusTip(reason)
            action.setToolTip(reason)
            if reason:
                action.setText(f"{macro.title} ({reason})")
            action.triggered.connect(lambda _checked=False, m=macro: self.load_macro(m))

    # Editing a step

    def _has_dialog(self, name: str) -> bool:
        if name not in self._operations:
            return False
        cls = self._operations[name]
        return bool(cls.dialog) or bool(cls().options_schema())

    def _steps_before(self, row: int) -> int:
        """How many ticked rows run before row `row`."""
        return (len(quick_steps(self._current.criterion.quick))
                + sum(1 for _step, enabled in self._rows[:row] if enabled))

    def edit_selected(self) -> bool:
        row = self.step_list.currentRow()
        return 0 <= row < len(self._rows) and self.edit_row(row)

    def edit_row(self, row: int, *, refresh: bool = True) -> bool:
        """Open row `row`'s own dialog over the state before it, and store
        what it accepts. True if accepted. The runner must already hold the
        rows before `row`; `refresh` reruns the chain afterwards."""
        step, _enabled = self._rows[row]
        if self._pending.isActive():
            self._refresh()
        if not self._has_dialog(step.operation):
            return False
        prepared, _index, reason = prepare(as_macro((step,)), self._operations)
        if prepared is None:
            self.status.setText(reason)
            return False
        operation, _values = prepared[0]
        before = self._steps_before(row)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # Rebuilds a checkpoint the byte cap dropped: seconds on a large image.
            chain = self._runner.chain(self._selected)
            # Even an empty or unticked region can be configured for the next sprite.
            base = (scratch(self._document) if chain is None
                    else chain.state_before(min(before, chain.reached)))
            weights = self._runner.weights(self._selected) if base.palette is not None else None
            initial = chain.state_before(0).palette if chain and weights is not None else None
        finally:
            QApplication.restoreOverrideCursor()

        def preview(spec) -> None:
            if not self.preview_box.isChecked():
                self._window._set_operation_preview(None)
            elif chain is not None:
                shown = state_preview(base) if spec is None else rebased(spec, base)
                if (base.palette is not None and isinstance(spec, WindowPreview)
                        and plain_chain(self.recipe()) is None):
                    # A region can preview a palette but never replace index pixels.
                    shown = replace(state_preview(base), palette=shown.palette)
                if weights is not None:
                    # Indexed regions blend once, from the palette before *any* of their steps.
                    shown = replace(shown, palette=blend_entries(initial, shown.palette, weights))
                self._window._set_operation_preview(shown)

        dialog = self._window.operation_dialog(operation, base, self, preview=preview)
        self._editing = row
        self._fill_list(select=row)
        try:
            accepted = dialog.exec_() == QDialog.Accepted
            values = dialog.values() if accepted else None
        finally:
            self._editing = None
            dialog.deleteLater()
        if accepted:
            self._rows[row][0] = step_from(
                step.operation, operation.options, values, self._operations
            )
        if refresh:
            self._refresh(select=row)
        return accepted

    # Showing it

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        row = self.step_list.row(item)
        if 0 <= row < len(self._rows):
            enabled = item.checkState() == Qt.Checked
            if enabled != self._rows[row][1]:
                # Deferred: the refresh clears the list, deleting the item mid-signal.
                self._rows[row][1] = enabled
                self._pending.start(0)

    def _refresh(self, select: int | None = None) -> None:
        """Rerun the chain, relist it and repaint the preview."""
        self._pending.stop()
        recipe = self.recipe()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._runner.run(recipe)
        finally:
            QApplication.restoreOverrideCursor()
        self._fill_regions()
        self._fill_list(select)
        self.recipe_row.sync(recipe)
        self._show_preview()
        self._show_region()
        self.region_panel.refresh_aim()

    # Aiming Quick adjust

    def _aim_region(self):
        """The selected region's `QuickRegion`, or why there is none."""
        return self._quick_region(self._selected, self._current.criterion)

    def _quick_region(self, index, criterion, *, cache=True):
        """Region `index`'s `QuickRegion` in the recipe the runner last ran,
        or why there is none. With `cache`, kept while the state the region
        starts from and its reach are the same objects: gathering a large
        layer takes most of a second."""
        if not criterion.enabled:
            return AIM_OFF
        if self._document.palette is not None and self._document.selection is not None:
            return SELECTION_ON_INDEXED_REASON
        result = self._runner.results[index]
        if result is None:
            return AIM_NOT_RUN
        if result.skipped:
            return AIM_EMPTY
        chain = self._runner.chain(index)
        if chain is None:
            # Refused before its chain was built, by its own criterion.
            return result.refused or AIM_NOT_RUN
        base = chain.state_before(0)
        weights = self._runner.weights(index)
        # Not `base.selection`: every rebuilt chain makes a new one from these two.
        key = (base.active_layer, base.palette, weights, self._document.selection)
        cached = self._aim_cache if cache else None
        if cached is not None and all(a is b for a, b in zip(cached[0], key, strict=True)):
            region = cached[1]
        else:
            region = quick_region(base, weights if base.palette is not None else None)
            if cache:
                self._aim_cache = (key, region)
        return AIM_EMPTY if region.is_empty else region

    def _aim_figures(self, kind):
        if self._pending.isActive():
            self._refresh()
        region = self._aim_region()
        if isinstance(region, str):
            return region
        return quick_now(region, self._current.criterion.quick, kind)

    def _aim_at(self, target):
        """Solve Quick adjust's Hue, Saturation and Lightness onto `target`,
        set them as one edit and rerun at once, so the 80 ms timer cannot
        clear the row's After line afterwards."""
        if self._pending.isActive():
            self._refresh()
        region = self._aim_region()
        if isinstance(region, str):
            return None
        changed, solution = quick_aim(region, self._current.criterion.quick, target)
        if changed:
            self.region_panel.set_quick(changed)
        self._refresh()
        return solution

    def _aim_closed(self) -> None:
        # Let go of the samples and the layers they were keyed on.
        self._aim_cache = None

    def _aim_region_name(self) -> str:
        return self._current.criterion.label

    def _aim_standing_note(self) -> str:
        return AIM_STEPS_NOTE if any(on for _step, on in self._rows) else ""

    def _row_suffixes(self) -> list[str]:
        result = self._runner.results[self._selected]
        results = result.steps if result else ()
        skipped = result.skipped if result else ""
        suffixes = []
        position = self._steps_before(0)
        for row, (_step, enabled) in enumerate(self._rows):
            if row == self._editing:
                suffixes.append(EDITING)
            elif not enabled or not self._current.criterion.enabled:
                suffixes.append(DISABLED)
            elif skipped:
                suffixes.append(skipped)
            elif position < len(results):
                result = results[position]
                suffixes.append(result.refused or ("" if result.changed else NO_CHANGE))
            else:
                suffixes.append(NOT_RUN)
            if enabled:
                position += 1
        return suffixes

    def _fill_list(self, select: int | None = None) -> None:
        current = self.step_list.currentRow() if select is None else select
        self.step_list.blockSignals(True)
        self.step_list.clear()
        for (step, enabled), suffix in zip(self._rows, self._row_suffixes()):
            text = short_description(step, self._operations, refusal=False)
            item = QListWidgetItem(f"{text}  [{suffix}]" if suffix else text)
            item.setToolTip(describe_step(step, self._operations))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
            self.step_list.addItem(item)
        self.step_list.blockSignals(False)
        if self._rows:
            self.step_list.setCurrentRow(max(0, min(current, len(self._rows) - 1)))
        self._update_buttons()

    def _show_preview(self) -> None:
        if self.preview_box.isChecked() and self._has_steps():
            self._window._set_operation_preview(state_preview(self._runner.final()))
        else:
            self._window._set_operation_preview(None)

    def _has_steps(self):
        return any(r.enabled and compile_steps(r) for r in self.recipe().regions)

    def _show_region(self):
        shown = self.show_box.isChecked() and self.show_box.isEnabled()
        self.outline(self._runner.weights(self._selected) if shown else None)

    def outline(self, weights) -> None:
        """Outline `weights` on the canvas, in `RegionRunner.weights`' form,
        or clear the outline for None."""
        outline = None
        if weights is not None:
            if self._document.palette is not None:
                doc = self._document
                # PNG pixels outside a short palette are displayed as transparent.
                lut = np.zeros(256, dtype=np.uint8)
                lut[:len(weights)] = np.rint(weights * 255)
                indices = (doc.active_layer.pixels if self._window.canvas.frame_view_enabled
                           else flatten_indices(doc.layers, doc.size, doc.palette,
                                                groups=doc.layer_groups))
                weights = lut[indices]
            outline = Selection.from_coverage(self._document.rect, weights)
        self._window.canvas.set_selection_preview(outline)

    def _update_buttons(self, _row: int = -1) -> None:
        row = self.step_list.currentRow()
        has = 0 <= row < len(self._rows)
        # Past a refused step there is no state to open the dialog over.
        chain = self._runner.chain(self._selected)
        reachable = has and (chain is None or self._steps_before(row) <= chain.reached)
        self.edit_button.setEnabled(
            reachable and self._has_dialog(self._rows[row][0].operation)
        )
        self.remove_button.setEnabled(has)
        self.up_button.setEnabled(has and row > 0)
        self.down_button.setEnabled(has and row < len(self._rows) - 1)
        reason = self._runner.refusal or ("" if self._has_steps() else NOTHING_TO_APPLY)
        if reason and chain is not None and chain.refusal and self._steps_before(0) == 0:
            rows = [n for n, (_, enabled) in enumerate(self._rows) if enabled]
            reason = chain.refusal_numbered(rows.__getitem__)
            if len(self._regions) > 1:
                reason = f"Region {self._selected + 1} ({self._current.criterion.label}): {reason}"
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(not reason)
        self.buttons.button(QDialogButtonBox.Ok).setToolTip(reason)
        self.status.setText(reason)


__all__ = ["RecolourWizardDialog"]
