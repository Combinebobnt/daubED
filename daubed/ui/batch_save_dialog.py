"""Save Batch As: write several open images at once, named from a pattern.

**No naming logic lives here.** Every field change re-runs
`core.name_pattern.plan_batch`, and the preview list and the readout show
what it returned. The window hands over plain rows and sets, so the dialog is
testable without a `MainWindow`, and the one filesystem question (what the
chosen folder already holds) comes back through a callable it is given.

**The preview list is the confirmation.** Each image is listed as its current
name, the name it would get and a note, and OK is greyed with the reason in
the readout when any row is blocked, the sprite sheet dialog's convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from PyQt5.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from daubed.core.name_pattern import (
    LETTERS,
    BatchPlan,
    BatchSource,
    FolderListing,
    plan_batch,
)
from daubed.io import formats
from daubed.ui.settings import MAX_BATCH_SAVE_NUMBER_START, BatchSaveFields

SAME_FORMAT_LABEL = "Same as each image"
PATTERN_TIP = (
    "{n} a number, {n:3} padded to 3 digits, {A} or {a} a letter (A to Z), "
    "{name} the image's current name, {{ and }} literal braces"
)


@dataclass(frozen=True)
class BatchRow:
    """One open image offered to the batch. `own_ext` is the extension
    "Same as each image" gives it: its own when writable, else PNG's."""

    source: BatchSource
    own_ext: str
    uid: int = 0


#: What the folder field's text names, read by the window.
FolderFacts = Callable[[str], FolderListing]


class BatchSaveDialog(QDialog):
    def __init__(
        self,
        selected: Sequence[BatchRow],
        everything: Sequence[BatchRow],
        *,
        fields: BatchSaveFields,
        folder: str,
        folder_facts: FolderFacts,
        other_entry_paths: set[str],
        group_member_paths: set[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save Batch As")
        self._selected = list(selected)
        self._everything = list(everything)
        self._folder_facts = folder_facts
        self._others = set(other_entry_paths)
        self._members = set(group_member_paths)
        self._plan = BatchPlan()

        layout = QVBoxLayout(self)

        scope_row = QHBoxLayout()
        self.selected_radio = QRadioButton(f"&Selected images ({len(self._selected)})")
        self.all_radio = QRadioButton(f"All &open images ({len(self._everything)})")
        self._scope = QButtonGroup(self)
        self._scope.addButton(self.selected_radio)
        self._scope.addButton(self.all_radio)
        can_select = len(self._selected) >= 2
        self.selected_radio.setEnabled(can_select)
        if not can_select:
            self.selected_radio.setToolTip("Select two or more images in the strip first.")
        (self.selected_radio if can_select else self.all_radio).setChecked(True)
        scope_row.addWidget(self.selected_radio)
        scope_row.addWidget(self.all_radio)
        scope_row.addStretch(1)
        layout.addLayout(scope_row)

        form = QFormLayout()
        self.pattern_edit = QLineEdit(fields.pattern)
        self.pattern_edit.setToolTip(PATTERN_TIP)
        form.addRow("&Pattern:", self.pattern_edit)

        starts = QHBoxLayout()
        self.number_start = QSpinBox()
        self.number_start.setRange(0, MAX_BATCH_SAVE_NUMBER_START)
        self.number_start.setValue(fields.number_start)
        self.letter_start = QComboBox()
        self.letter_start.addItems(list(LETTERS))
        self.letter_start.setCurrentIndex(max(0, LETTERS.find(fields.letter_start)))
        number_label = QLabel("&Numbers start at:")
        number_label.setBuddy(self.number_start)
        letter_label = QLabel("&Letters start at:")
        letter_label.setBuddy(self.letter_start)
        starts.addWidget(number_label)
        starts.addWidget(self.number_start)
        starts.addSpacing(12)
        starts.addWidget(letter_label)
        starts.addWidget(self.letter_start)
        starts.addStretch(1)
        form.addRow(starts)

        self.format_combo = QComboBox()
        self.format_combo.addItem(SAME_FORMAT_LABEL, "")
        for label, exts in formats.WRITABLE_FORMATS:
            self.format_combo.addItem(label, exts[0])
        index = self.format_combo.findData(fields.format)
        self.format_combo.setCurrentIndex(max(0, index))
        form.addRow("&Format:", self.format_combo)

        folder_row = QHBoxLayout()
        self.folder_edit = QLineEdit(folder)
        browse = QPushButton("&Browse...")
        browse.clicked.connect(self._browse)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        # A label added beside a layout gets no buddy, so it would print its "&".
        folder_label = QLabel("F&older:")
        folder_label.setBuddy(self.folder_edit)
        form.addRow(folder_label, folder_row)
        layout.addLayout(form)

        self.preview = QTreeWidget()
        self.preview.setColumnCount(3)
        self.preview.setHeaderLabels(["Image", "Saved as", "Note"])
        self.preview.setRootIsDecorated(False)
        self.preview.setSelectionMode(QTreeWidget.NoSelection)
        layout.addWidget(self.preview, 1)

        self.readout = QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        for signal in (
            self.pattern_edit.textChanged,
            self.number_start.valueChanged,
            self.letter_start.currentIndexChanged,
            self.format_combo.currentIndexChanged,
            self.folder_edit.textChanged,
            self._scope.buttonToggled,
        ):
            signal.connect(self._replan)
        self.resize(620, 420)
        self._replan()

    # Answers

    @property
    def ok_button(self) -> QPushButton:
        return self._buttons.button(QDialogButtonBox.Ok)

    def rows(self) -> list[BatchRow]:
        """The images in the chosen scope, in strip order."""
        return self._selected if self.selected_radio.isChecked() else self._everything

    def plan(self) -> BatchPlan:
        return self._plan

    def fields(self) -> BatchSaveFields:
        return BatchSaveFields(
            pattern=self.pattern_edit.text(),
            number_start=self.number_start.value(),
            letter_start=self.letter_start.currentText(),
            format=self.format_combo.currentData() or "",
        )

    # Internals

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Save batch in folder", self.folder_edit.text()
        )
        if chosen:
            self.folder_edit.setText(chosen)

    def _replan(self, *_args) -> None:
        rows = self.rows()
        chosen = self.format_combo.currentData() or ""
        by_source = {id(row.source): row for row in rows}

        def ext_for(source: BatchSource) -> str:
            return chosen or by_source[id(source)].own_ext

        listing = self._folder_facts(self.folder_edit.text())
        self._plan = plan_batch(
            [row.source for row in rows],
            self.pattern_edit.text(),
            listing.folder,
            ext_for,
            number_start=self.number_start.value(),
            letter_start=self.letter_start.currentText(),
            existing_names=listing.names,
            links=listing.links,
            folder_problem=listing.problem,
            other_entry_paths=self._others,
            group_member_paths=self._members,
        )
        self.preview.clear()
        for planned in self._plan.rows:
            note = planned.block or ", ".join(planned.notes)
            target = planned.target.name if planned.target is not None else ""
            QTreeWidgetItem(self.preview, [planned.source_label, target, note])
        for column in range(2):
            self.preview.resizeColumnToContents(column)
        self.readout.setText(self._readout_text())
        self.ok_button.setEnabled(self._plan.ok)

    def _readout_text(self) -> str:
        plan = self._plan
        if plan.blocked_reason is not None:
            return plan.blocked_reason
        count = len(plan.rows)
        text = f"Writes {count} {'image' if count == 1 else 'images'}"
        replaces = plan.replace_count
        if replaces:
            text += f", replaces {replaces} existing {'file' if replaces == 1 else 'files'}"
        return text


__all__ = ["BatchRow", "BatchSaveDialog", "FolderFacts", "SAME_FORMAT_LABEL"]
