"""The values prompt behind Edit > Select by Colour, Select Palette Range and
Feather Selection.

One dialog for any region command with options, its rows generated from the
command's schema through `option_fields.field_for_option`, the same widgets
an operation dialog shows. The tolerance channel limits grey unless Per
channel is ticked, as the wand's popup does.

**A live outline, debounced.** A value change schedules one region compute
on the GUI thread after `PREVIEW_DELAY_MS`, handed to the canvas as an
uncommitted outline, never written into the document. A slider recomputes
on release rather than per tick: a per-channel match on a 5000x5000 layer
costs about half a second, and a dragged slider would otherwise freeze the
dialog over and over. The readout says how many pixels the region holds,
and OK greys when it would hold none, since a command that leaves nothing
selected refuses rather than deselecting. A feather that would change
nothing (Select All, every edge an image edge) greys OK too; one leaving no
pixel at 50% or more says so and keeps OK, as the command allows it.

**No preview without an image the command can run on.** The macro editor
opens Feather Selection's dialog with no image needed, since a radius means
the same on any image; the readout then says why nothing is outlined, and OK
stays live. For the same reason the macro editor passes
`judge_result=False` for it: a radius that leaves nothing to feather on the
open image (Select All) still says so, but OK stays live, since the step is
for other images too.

**Restore Defaults puts back what the command opens with when nothing is
remembered** (`defaults`): for Select by Colour that is the primary colour
and the wand's settings, not the schema's black at 0%. Without `defaults`
it falls back to the schema's. The **?** button lists each option's label
and tip, the way an operation dialog's does.

`values()` is read back only after `exec_()` returns `Accepted`; the window
then runs the command through the same `MacroCommand.run` a macro replay
calls, so a recorded step and the menu command cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from daubed.core.match_options import (
    CHANNEL_LIMIT_OPTIONS,
    PER_CHANNEL_OPTION,
    TOLERANCE_OPTION,
)
from daubed.ops.base import HelpEntry
from daubed.ops.macro_commands import (
    FEATHER_SELECTION_BELOW_HALF,
    FEATHER_SELECTION_NO_EDGE,
    MACRO_COMMANDS,
    colour_region,
    feather_region,
    palette_range_region,
)
from daubed.ui.dialog_help import install_help_button
from daubed.ui.option_fields import (
    OptionSliderField,
    align_unit_labels,
    field_for_option,
    option_row,
)

#: How long after the last edit the outline is recomputed.
PREVIEW_DELAY_MS = 150

NOTHING_WOULD_BE_SELECTED = "Nothing would be selected."
#: The readout when there is no image the command could preview on.
NO_PREVIEW_WITHOUT_IMAGE = "No preview: no image is open."
#: Before a refusal shown as the readout, where OK stays live.
NO_PREVIEW_PREFIX = "No preview: "

#: The help book page every selection command is described on.
HELP_PAGE = "05-selections-and-moving"

#: The region each previewing command would leave, by command id.
REGIONS = {
    "edit-select-colour": colour_region,
    "edit-select-palette-range": palette_range_region,
    "edit-feather-selection": feather_region,
}

INTROS = {
    "edit-select-colour": (
        "Select every pixel of the active layer near a colour. Steps after "
        "this one in a macro act inside the selection."
    ),
    "edit-select-palette-range": (
        "Select every pixel of the active layer whose palette index lies in "
        "a range. Steps after this one in a macro act inside the selection."
    ),
    "edit-feather-selection": (
        "Soften the selection's edge over a radius, so it fades out instead of "
        "stopping hard. No pixel changes until something paints, erases or "
        "fills through the selection."
    ),
}


def pixels_text(count: int) -> str:
    return f"{count} pixel{'' if count == 1 else 's'} selected."


class SelectionCommandDialog(QDialog):
    """Ask for a region command's values, previewing the region live."""

    def __init__(
        self,
        command_id: str,
        document,
        values: dict,
        preview: Callable[..., None],
        parent: QWidget | None = None,
        *,
        defaults: dict | None = None,
        judge_result: bool = True,
    ) -> None:
        super().__init__(parent)
        self._command_id = command_id
        self._command = MACRO_COMMANDS[command_id]
        self._document = document
        self._region = REGIONS[command_id]
        self._preview = preview
        self._values = dict(values)
        self._judge_result = judge_result
        schema_defaults = {
            option.name: option.default for option in self._command.options_schema()
        }
        self._defaults = {**schema_defaults, **(defaults or {})}
        self.setWindowTitle(self._command.title)

        layout = QVBoxLayout(self)
        intro = QLabel(INTROS[command_id])
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        layout.addLayout(form)
        self.fields: dict[str, QWidget] = {}
        units = []
        for option in self._command.options_schema():
            field = field_for_option(
                option,
                self._values[option.name],
                lambda value, name=option.name: self._edited(name, value),
                allow_slider=True,
                unit_beside=True,
            )
            field.setToolTip(option.tip)
            if isinstance(field, OptionSliderField):
                field.slider.sliderReleased.connect(self._schedule)
            self.fields[option.name] = field
            row = option_row(field, option)
            unit = getattr(row, "unit_label", None) or getattr(field, "unit_label", None)
            if unit is not None:
                units.append(unit)
            form.addRow(f"{option.label}:", row)
        align_unit_labels(units)

        self.readout = QLabel()
        # A refusal can run to two lines; unwrapped it would widen the dialog.
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self.restore_defaults
        )
        self.help_button = install_help_button(
            self,
            self.buttons,
            self._help_entries,
            title=self._command.title,
            summary=INTROS[command_id],
            page=HELP_PAGE,
            find=self._command.title,
        )
        layout.addWidget(self.buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(PREVIEW_DELAY_MS)
        self._timer.timeout.connect(self.recompute)

        self._grey_channels()
        self.recompute()

    def values(self) -> dict:
        return dict(self._values)

    @property
    def ok_button(self):
        return self.buttons.button(QDialogButtonBox.Ok)

    @property
    def restore_button(self):
        return self.buttons.button(QDialogButtonBox.RestoreDefaults)

    def _help_entries(self) -> tuple:
        return tuple(
            HelpEntry(option.label, option.tip, option=option)
            for option in self._command.options_schema()
        )

    def restore_defaults(self) -> None:
        """Set every built field back to `defaults` without each reporting an
        edit, then recompute once. An unbuilt field holds no value to reset."""
        for option in self._command.options_schema():
            if option.unbuilt_reason or option.name not in self.fields:
                continue
            value = self._defaults[option.name]
            self._values[option.name] = value
            self.fields[option.name].show_value(value)
        self._grey_channels()
        self.recompute()

    def _edited(self, name: str, value) -> None:
        self._values[name] = value
        if name == PER_CHANNEL_OPTION:
            self._grey_channels()
        field = self.fields.get(name)
        if isinstance(field, OptionSliderField) and field.slider.isSliderDown():
            return  # recomputed on release
        self._schedule()

    def _schedule(self) -> None:
        self._timer.start()

    def _grey_channels(self) -> None:
        if PER_CHANNEL_OPTION not in self._values:
            return
        per_channel = bool(self._values[PER_CHANNEL_OPTION])
        if TOLERANCE_OPTION in self.fields:
            self.fields[TOLERANCE_OPTION].setEnabled(not per_channel)
        for name in CHANNEL_LIMIT_OPTIONS:
            if name in self.fields:
                self.fields[name].setEnabled(per_channel)

    def recompute(self) -> None:
        """Compute the region now and show it, its pixel count and whether
        OK can land it."""
        self._timer.stop()
        document = self._document
        reason = (
            NO_PREVIEW_WITHOUT_IMAGE
            if document is None
            else self._command.refusal(document, self._values)
        )
        if reason:
            # Only the macro editor gets here: the menu refuses first.
            self._preview(None)
            if not reason.startswith(NO_PREVIEW_PREFIX):
                reason = NO_PREVIEW_PREFIX + reason
            self.readout.setText(reason)
            self.ok_button.setEnabled(True)
            return
        candidate = self._region(document, self._values)
        ok = candidate is not None
        if candidate is not None and candidate.is_empty:
            candidate, ok = None, False
        # The candidate is already combined with the existing selection in
        # every mode, so the committed outline would only contradict it.
        self._preview(candidate, hide_existing=True)
        if candidate is None:
            text = NOTHING_WOULD_BE_SELECTED
        elif self._command_id != "edit-feather-selection":
            text = pixels_text(candidate.pixel_count)
        elif candidate == document.selection:
            text, ok = FEATHER_SELECTION_NO_EDGE, False
        elif candidate.pixel_count == 0:
            text = FEATHER_SELECTION_BELOW_HALF
        else:
            text = pixels_text(candidate.pixel_count)
        self.readout.setText(text)
        self.ok_button.setEnabled(ok or not self._judge_result)

    def done(self, result: int) -> None:
        self._timer.stop()
        self._preview(None)
        super().done(result)


__all__ = [
    "HELP_PAGE",
    "NO_PREVIEW_PREFIX",
    "NO_PREVIEW_WITHOUT_IMAGE",
    "NOTHING_WOULD_BE_SELECTED",
    "PREVIEW_DELAY_MS",
    "REGIONS",
    "SelectionCommandDialog",
    "pixels_text",
]
