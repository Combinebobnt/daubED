"""Transfer Steps: pick adjustments and effects already applied to one image
out of its history and run them on other open images, or save them as a
macro, with no values typed in again.

**Built once, from the active image (the source), when it opens.** Every
adjustment or effect run on an image remembers which operation it was and
the values it was applied with, so the source's undo history reads back as a
list of steps. Only the applied steps are listed, oldest first: an undone
step is not part of what produced the image.

**What cannot be transferred is listed anyway, greyed.** Painting,
selections, layer commands and Image-menu changes are tied to this image's
own pixels or layout, so a list that silently left them out would read as
the history being incomplete.

**The source is never a target**, in any scope, including a group it belongs
to; running on it would repeat its own steps. Each target gains one undo
entry, `Transfer from "<source>"`.

**Modal, and the window does the work.** Nothing can edit the source while
the dialog is open, and Apply goes through `MainWindow.transfer_steps`, the
same loop a saved macro runs through, so the progress dialog, rollback and
summary are the ones a macro run gets. The dialog stays open after Apply so
the steps can go to another target.
"""

from __future__ import annotations

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyleOptionViewItem,
    QVBoxLayout,
)

from daubed.ui.macro_dialog import _StepDelegate

#: Why a history row cannot be checked.
UNTRANSFERABLE_TIP = (
    "Only adjustments and effects that recorded their values can be "
    "transferred. Painting, selections, and layer, Image-menu and palette "
    "commands are tied to this image's pixels or layout."
)

#: The note on a step that ran inside a selection.
IN_SELECTION_TIP = (
    "Ran inside a selection here; on another image it applies within that "
    "image's own selection, or to the whole layer if it has none."
)

#: Why both actions are greyed when the history holds nothing to transfer.
NO_TRANSFERABLE_STEPS = "No adjustment or effect steps in this image's history."

#: Why both actions are greyed when every step is unchecked.
NO_CHECKED_STEP = "Check at least one step."

#: Why Apply is greyed on a group with no open member but the source.
GROUP_HAS_NO_TARGET = "Open another image from this group to transfer these steps to it."

#: What each value line of a step's row starts with, under its title.
VALUE_INDENT = "    "


def step_text(step, in_selection: bool = False) -> str:
    """One row's text: the operation's title on the first line, then one
    indented "Label: value" line per value other than its default, and a
    last line counting the values left out at their defaults.

    Hue / Saturation alone has 45 values, almost all of them usually at
    their defaults, so listing every one made a row taller than the list.
    """
    from daubed.ops.macro import describe_step_changes

    heading, values, at_default = describe_step_changes(step)
    if in_selection:
        heading += " (in a selection)"
    lines = [heading, *(f"{VALUE_INDENT}{label}: {value}" for label, value in values)]
    if at_default == 1:
        lines.append(f"{VALUE_INDENT}1 more at its default")
    elif at_default:
        lines.append(f"{VALUE_INDENT}{at_default} more at their defaults")
    return "\n".join(lines)


class _TopCheckDelegate(_StepDelegate):
    """`_StepDelegate` with the check box beside a row's first line instead
    of centred on the whole row, where a tall row put it out of view.

    The style centres the box in whatever rect it is given and offers no
    alignment for it, so the box is drawn here, and the click that toggles
    it is tested against the same rect. The text keeps the exact rect the
    style would give it, so it wraps at the width the size hint measured.
    """

    def check_rect(self, option):
        """Where the check box is drawn and clicked, for a full row `option`."""
        style = self._style(option)
        centred = style.subElementRect(QStyle.SE_ItemViewItemCheckIndicator, option, option.widget)
        line = option.fontMetrics.lineSpacing()
        top = option.rect.top() + max(0, (line - centred.height()) // 2)
        return centred.translated(0, top - centred.top())

    @staticmethod
    def _style(option):
        return option.widget.style() if option.widget is not None else QApplication.style()

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.rect = option.rect.adjusted(0, 0, 0, -self.GAP)
        if not opt.features & QStyleOptionViewItem.HasCheckIndicator:
            super().paint(painter, option, index)
            return
        style = self._style(opt)
        widget = opt.widget
        with_check = style.subElementRect(QStyle.SE_ItemViewItemText, opt, widget)
        text = QStyleOptionViewItem(opt)
        text.features &= ~QStyleOptionViewItem.HasCheckIndicator
        without_check = style.subElementRect(QStyle.SE_ItemViewItemText, text, widget)
        text.rect = opt.rect.adjusted(with_check.left() - without_check.left(), 0, 0, 0)
        text.displayAlignment = (opt.displayAlignment & Qt.AlignHorizontal_Mask) | Qt.AlignTop
        style.drawPrimitive(QStyle.PE_PanelItemViewItem, opt, painter, widget)
        style.drawControl(QStyle.CE_ItemViewItem, text, painter, widget)
        box = QStyleOptionViewItem(opt)
        box.rect = self.check_rect(opt)
        box.state = box.state & ~QStyle.State_HasFocus
        box.state |= {
            Qt.Unchecked: QStyle.State_Off,
            Qt.PartiallyChecked: QStyle.State_NoChange,
            Qt.Checked: QStyle.State_On,
        }[opt.checkState]
        style.drawPrimitive(QStyle.PE_IndicatorItemViewItemCheck, box, painter, widget)

    def editorEvent(self, event, model, option, index):
        # The base class tests a click against the box centred in the rect
        # it is handed, so hand it a rect of the box's own height.
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.rect = option.rect.adjusted(0, 0, 0, -self.GAP)
        box = self.check_rect(opt)
        band = QStyleOptionViewItem(option)
        band.rect = QRect(option.rect.left(), box.top(), option.rect.width(), box.height())
        return super().editorEvent(event, model, band, index)


class TransferStepsDialog(QDialog):
    """Lists the source image's applied steps; transfers or saves the
    checked ones through the window."""

    def __init__(self, window) -> None:
        from daubed.ops.provenance import extract, truncated
        from daubed.ui.history_panel import BASE_ROW_EVICTED_TEXT, BASE_ROW_EVICTED_TIP

        super().__init__(window)
        self._window = window
        self._source = window._docset.active
        history = self._source.document.history
        self._steps = extract(history)
        self._name = window._docset.display_name(self._source)
        self.setWindowTitle("Transfer Steps")
        self.setModal(True)

        heading = QLabel(f"Steps applied to {self._name}, oldest first:")
        heading.setTextFormat(Qt.PlainText)
        heading.setWordWrap(True)

        self.truncated_note = QLabel(f"{BASE_ROW_EVICTED_TEXT}.")
        self.truncated_note.setToolTip(BASE_ROW_EVICTED_TIP)
        self.truncated_note.setVisible(truncated(history))

        self.step_list = QListWidget()
        self.step_list.setWordWrap(True)
        self.step_list.setSelectionMode(QListWidget.NoSelection)
        # Each row is several lines, so rows need a gap and pixel scrolling.
        self.step_list.setItemDelegate(_TopCheckDelegate(self.step_list))
        self.step_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        for step in self._steps:
            if step.provenance is None:
                item = QListWidgetItem(step.description)
                item.setFlags(Qt.NoItemFlags)
                item.setToolTip(UNTRANSFERABLE_TIP)
            else:
                provenance = step.provenance
                item = QListWidgetItem(step_text(provenance.step, provenance.in_selection))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                if step.provenance.in_selection:
                    item.setToolTip(IN_SELECTION_TIP)
            self.step_list.addItem(item)
        self.step_list.itemChanged.connect(self._update_buttons)

        self.target_combo = QComboBox()
        self._fill_targets()
        self.target_combo.currentIndexChanged.connect(self._update_buttons)
        self.apply_button = QPushButton("&Apply")
        self.apply_button.clicked.connect(self.apply)
        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Transfer to:"))
        target_row.addWidget(self.target_combo, 1)
        target_row.addWidget(self.apply_button)

        self.summary = QLabel()
        # The summary quotes file names and user-typed titles, so no markup.
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.save_button = buttons.addButton("&Save as Macro...", QDialogButtonBox.ActionRole)
        self.save_button.clicked.connect(self.save_as_macro)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addWidget(self.step_list, 1)
        layout.addWidget(self.truncated_note)
        layout.addLayout(target_row)
        layout.addWidget(self.summary)
        layout.addWidget(buttons)

        self._update_buttons()
        self.resize(560, 400)

    # Contents

    def _fill_targets(self) -> None:
        from daubed.ui.main_window import (
            MACRO_SCOPE_ENTRY,
            MACRO_SCOPE_GROUP,
            MACRO_SCOPE_OTHERS,
            MACRO_SCOPE_SELECTED,
        )

        docset = self._window._docset
        # The source is never a target, so it is not counted among them; one
        # selected target is already offered by name below.
        count = sum(entry is not self._source for entry in docset.selection())
        if count > 1:
            self.target_combo.addItem(f"Selected images ({count})", (MACRO_SCOPE_SELECTED, None))
        self.target_combo.addItem("Other open images", (MACRO_SCOPE_OTHERS, None))
        for name in self._window.document_groups.names():
            self.target_combo.addItem(f'Group "{name}"', (MACRO_SCOPE_GROUP, name))
        for entry in docset:
            if entry is not self._source:
                self.target_combo.addItem(
                    docset.display_name(entry), (MACRO_SCOPE_ENTRY, entry.uid)
                )

    @property
    def source(self):
        return self._source

    @property
    def steps(self):
        """Every row, as `extract` read it."""
        return list(self._steps)

    def checked_steps(self) -> tuple:
        """The `MacroStep`s of the checked rows, oldest first."""
        return tuple(
            step.provenance.step
            for row, step in enumerate(self._steps)
            if step.provenance is not None
            and self.step_list.item(row).checkState() == Qt.Checked
        )

    def _refusal(self) -> tuple[str, str]:
        """`(apply_reason, save_reason)`: why each action is greyed, or ""."""
        from daubed.ui.main_window import (
            MACRO_SCOPE_GROUP,
            STOP_RECORDING_FIRST,
            TRANSFER_NEEDS_ANOTHER_IMAGE,
        )

        if not any(step.transferable for step in self._steps):
            return NO_TRANSFERABLE_STEPS, NO_TRANSFERABLE_STEPS
        if not self.checked_steps():
            return NO_CHECKED_STEP, NO_CHECKED_STEP
        if not any(entry is not self._source for entry in self._window._docset):
            return TRANSFER_NEEDS_ANOTHER_IMAGE, ""
        scope, target = self.target_combo.currentData()
        if scope == MACRO_SCOPE_GROUP:
            entries, _members, _closed = self._window._macro_targets(
                scope, target, exclude=self._source
            )
            if not entries:
                return GROUP_HAS_NO_TARGET, ""
        if self._window.macro_recorder.is_recording:
            return STOP_RECORDING_FIRST, ""
        return "", ""

    def _update_buttons(self, *_args) -> None:
        apply_reason, save_reason = self._refusal()
        self.apply_button.setEnabled(not apply_reason)
        apply_tip = apply_reason or "Run the checked steps on the chosen images."
        self.apply_button.setToolTip(apply_tip)
        self.apply_button.setStatusTip(apply_tip)
        self.save_button.setEnabled(not save_reason)
        save_tip = save_reason or "Save the checked steps as a new macro."
        self.save_button.setToolTip(save_tip)
        self.save_button.setStatusTip(save_tip)

    # Actions

    def apply(self) -> list | None:
        """Run the checked steps on the chosen target and show the result."""
        steps = self.checked_steps()
        if not steps:
            return None
        scope, target = self.target_combo.currentData()
        results = self._window.transfer_steps(steps, scope, target, source=self._source)
        lines = [self._window.status_message]
        if results is not None:
            lines += self._window.last_macro_summary
        self.summary.setText("\n".join(lines))
        return results

    def save_as_macro(self):
        """Ask for a title and save the checked steps as a macro: a new one,
        or one whose title they share, if the user chooses to replace it."""
        steps = self.checked_steps()
        if not steps:
            return None
        path = self._window.save_steps_as_macro(steps, self)
        self.summary.setText(self._window.status_message)
        return path


__all__ = ["TransferStepsDialog"]
