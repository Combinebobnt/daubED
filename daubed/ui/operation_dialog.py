"""The parameter dialog for an operation with declared options.

Renders `options_schema()` through `field_for_option`, the same widgets and
the same two hard-won behaviours the tool-options strip uses (the
`ShortcutOverride` refusal, the uncapped combo width), so an operation's
dialog and a tool's strip cannot render one option two different ways.

**Values are collected locally and only written into the operation on
accept.** `field_for_option`'s `on_change` could write straight through to
`operation.set_option` the way the strip does, but a tool option is applied
live with nothing to cancel, and this dialog has a Cancel: it must discard a
half-typed edit rather than leaving it sitting in the operation for next
time, which writing straight through would do.

**Document-driven greying goes through `option_state`, not `option.is_built`
alone.** `option.is_built` is a schema-level fact, true or false regardless
of what is open; `option_state(name, document)` additionally answers "does
this particular option apply to *this* document", the way Outline's palette-
index and RGBA colour options each apply to only one document kind. The
field shows `option_state`'s value (the effective one), never the raw stored
value, the same reason `ui/toolbars.py`'s `_apply_option_states` reads
`option_state` rather than `option` for a tool. A disabled field is left
unwritten in `_values`, since `field_for_option` never wires `on_change` for
a schema-unbuilt option and a disabled widget cannot report a user edit for a
greyed one either, so accepting the dialog cannot overwrite the option's real
stored preference with the placeholder it displayed.

**The greying is re-asked on every edit, against the unsaved values.** An
addon operation's field can be greyed by another option's value as well as by
the document. Asking once at open would miss later changes to that value, so
every value change restates every field through `option_state_at`, which
answers from this dialog's `_values` rather than the operation's stored ones.
A field greyed by a value comes back when that value changes, showing and
reporting its own value again; one greyed by the document stays greyed, since
the document cannot change while the dialog is open. Per-choice refusals are
applied once at open and not re-asked: every one so far depends on the document alone.

**One option's edit can move another's value, through `follow_edit`.**
Posterize's Linked red, green and blue are the case: dragging one moves all
three. The operation says which values follow, since that is a rule about
the operation rather than about widgets, and the dialog only shows each moved
value in its field. A field greyed by a value keeps its own entry in
`_values` meanwhile, so a count set before switching mode is still there
after switching back.

**The image's level counts are taken once, at open, and only for a field
that asks.** A field with `set_histograms` (the curve editor, which paints a
histogram behind its graph) is handed `core/histogram.py`'s
`tone_histograms`, counted a single time however many fields want it. The
count costs hundreds of milliseconds at 5000x5000, so a dialog with no such
field never pays it, and no edit or channel switch repeats it: the dialog is
modal, so the document cannot move under it. With no document there is
nothing to count, and the field keeps a plain pane. The one modeless case is
the Effect Brush's settings window (`ui/effect_brush_settings.py`), which
renews this count and the stops cache when it is activated, or rebuilds a
showing preview, after the image moved.

A zero-parameter operation never reaches this: `MainWindow.run_operation`
applies it directly, with no dialog to show.

**It meets the custom-dialog contract too**, the one `ui/custom_dialogs.py`
states: `(operation, document=None, parent=None, *, preview=None, layers=None)`,
`exec_()` and `values()`. So `MainWindow.run_operation` opens either kind through one
path and clears the preview in one `finally`, rather than keeping a branch
where a reject or an exception inside `exec_()` leaves a preview on the
canvas for only one of the two.

**A live gradient bar is re-asked on every edit too**, against the same
unsaved values (`gradient_bars.LIVE_GRADIENTS`): Color Balance's bars follow
Method, Range and Preserve luminosity, Tint's follows the chosen colour,
Sepia's follows Method. A bar never
reads its own slider or a sibling slider, so dragging recomputes an identical
ramp and `OptionSliderField.set_gradient` restyles nothing.

**An operation that sets `presets` gets a preset row** (`ui/preset_row.py`)
as the form's first row, spanning both columns with its own "Preset" caption.
The row has a fixed minimum width (the combo and the Presets button), and in
the field column that minimum would add to the widest label, which put
Sharpen past the dialog width cap; spanning, it only needs to fit beside the
form rather than add to it. A preset holds only some keys, so choosing one sets
those and leaves the rest as they are, through `_apply_preset`; the row is
re-synced after every edit, so it names the preset the values match, or
Custom.

**An operation that sets `dialog_sections` gets tabs**, one form per
section, under the rows no section names. Tabs rather than a scroll area: a
scrolled form hides rows just as well and adds a second scroll bar beside the
canvas. A tab whose options *show* a value other than their default gains a
marker, refreshed on every path that moves a value (an edit, a preset,
Restore Defaults), so a preset or a remembered value cannot hide in a tab
nobody opened. Greying is unchanged, since each row's label comes from its
own page's form.

**A stops editor draws through the operation's `stops_drawing` hook**, asked
on every edit, so the bar shows the gradient as the image will go through it
(its blend, Smooth, flat Steps, and its alpha only where the image takes it)
without this dialog knowing which options decide that. `stops_sources` (stop
lists its Stops menu offers, such as Gradient Map's palette range) and
`stops_histogram` (where the image lands, drawn above the bar) are asked on
the same paths, the second with a cache this dialog keeps for its life, so
the image is counted once and only re-placed per edit.

**`pick=` is this dialog's alone**, beside `preview=`: the window's way to
read a colour off the canvas, handed to every stops editor for its Pick
Colour from Image. The hand-built dialogs keep the contract above without it,
so the window passes it only when it opens this one.

**Passes `allow_slider=True` to `field_for_option`.** This dialog is exactly
the wider surface `option_fields.py`'s own docstring contrasts with
`ToolOptionsStrip`: a modal parameter dialog has room for a slider beside the
spin box, so an option that opts in via its schema `slider` flag renders as
one here, while the strip (which passes no such keyword) stays unaffected by
that same flag on any option it happens to share. `unit_beside=True` is the
same kind of opt-in: a number's unit ("deg", "%") is drawn beside its box
here rather than inside it, the unit labels share one width so the boxes
keep a right-edge column, and the strip keeps its in-box suffix.

**A random seed opens on a fresh value, drawn once per opening.** An
`IntOption` that sets `randomize_on_open` gets a value from `fresh_value`
when the dialog is built, never the one it opened with, so a user who never
touches Seed still sees a new grain, field or pick each time. Nothing redraws
it afterwards: previews, edits and presets all work from that one draw, and a
preset that holds the seed replaces it. The draw is this dialog's default for
the option, so Restore Defaults and the option's reset button return to it
rather than to the schema `default` (which would reinstate the fixed seed),
and it never marks a tab. Nothing is written into the operation before
Accepted, so Cancel leaves the remembered seed alone, and the operation's
stored value, scripts and macros never randomize: an accepted seed is stored
and recorded like any other value, so a recorded macro replays it exactly.

**Each built field carries its option's `tip`**, as its tooltip and status
tip, swapped for the reason while it is greyed. The **?** button
(`ui/dialog_help.py`) lists every tip at once, with each greyed field's
reason as of the click, from the operation's `help_entries`.

**Every built number gets a reset button after its field**, which puts that
one option back to its default (the schema `default`, or a seed's opening
draw) and nothing else. It does not go through `_set_value`: `follow_edit`
would move Posterize's other two Linked channels with it, where the reset is
meant to leave every other stored value as it was. Its button is greyed with
its field, so a reset cannot erase a preference the field is keeping behind
a placeholder. A reset that changes nothing pushes no preview, but still
re-shows the field, so text typed and not yet committed is replaced by the
default.
"""

from __future__ import annotations

import random
from dataclasses import replace

from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from daubed.core.gradient_map import RampDrawing
from daubed.core.options import GradientOption, IndexOption, IntOption, PoolOption, fresh_value
from daubed.ops.base import PREVIEW_REVEAL, dialog_order
from daubed.ui.brush_host import BrushHost
from daubed.ui.dialog_help import install_help_button, option_tooltip, plain_title
from daubed.ui.dialog_layout import grow_to_fit, plain_label
from daubed.ui.gradient_bars import LIVE_GRADIENTS, ramp_stops
from daubed.ui.option_fields import (
    OptionSliderField,
    ValueResetButton,
    align_unit_labels,
    field_for_option,
    format_value,
    has_value_reset,
    option_row,
)

#: A section tab's page margin, tighter than a form's default so the tab
#: frame does not widen the dialog.
SECTION_PAGE_MARGIN = 6

#: Appended to a section tab's title while any of its options is off default.
SECTION_MARK = " *"

#: Draws every `randomize_on_open` seed; OS-seeded, replaced by tests.
_seed_rng = random.Random()


def built_values(operation, values: dict) -> dict:
    """`values` cut to `operation`'s built options: a resolved map includes
    even the unbuilt defaults `set_option` refuses."""
    return {
        option.name: values[option.name] for option in operation.options_schema()
        if option.is_built and option.name in values
    }


def preview_checkbox(
    operation, values: dict, document, on_toggled, *, always: bool = False,
) -> QCheckBox | None:
    """The dialog's "Preview" checkbox, or None when `operation` previews
    nothing at `values` (the dialog's opening values).

    Shared by the generated dialog and the hand-built ones, so both decide
    whether to offer it the same way. Checked unless the operation sets
    `preview_default = False`, which a preview too slow to follow every
    value change does.

    `always` skips the opening probe for a dialog where a refused draft can
    become previewable after an edit. It does not change which specs are built.
    """
    from daubed.core.preview import preview_for

    if not always and preview_for(operation, values, document) is None:
        return None
    box = QCheckBox("Preview")
    box.setChecked(getattr(operation, "preview_default", True))
    box.toggled.connect(lambda _checked: on_toggled())
    return box


def previewing(box: QCheckBox | None) -> bool:
    """Whether a dialog carrying `box` should push a spec at all."""
    return box is None or box.isChecked()


def _show_tip(field, text: str) -> None:
    """Hang `text` on `field` as its tooltip (escaped: an addon's tip or
    reason is untrusted) and its status tip (raw: Qt never parses that)."""
    field.setToolTip(option_tooltip(text))
    field.setStatusTip(text)


def _keybind(parent, command_id: str) -> tuple[str, ...]:
    """The user's key for `command_id` from the window, or the shipped
    default when there is no window to ask (a parentless test dialog)."""
    if parent is not None and hasattr(parent, "keybinds_for"):
        return parent.keybinds_for(command_id)
    from daubed.ui import command_registry

    return command_registry.bound_keys(command_registry.default_for(command_id))


class OperationDialog(BrushHost, QDialog):
    """One row per declared option, an OK/Cancel/Restore Defaults set and the
    **?** button, nothing else.

    Restore Defaults resets every resettable field to its schema `default` (a
    random seed to its opening draw) and updates `_values` to match, but does
    not accept the dialog: the user still reviews the result and can Cancel
    out of it, same as any other edit here.
    A field the *document* would still grey once the defaults are in is not
    reset: it may be showing a placeholder (a distortion's Supersample shown
    off on an indexed image), and the stored preference behind it is kept for
    the next document it does apply to. A field greyed by another option's
    *value* by an addon is reset like any other. Both are asked against the
    restored values, not the current ones, so a field an addon greys by value
    is reset along with the option that greyed it.
    """

    def __init__(
        self,
        operation,
        document=None,
        parent=None,
        *,
        preview=None,
        pick=None,
        layers=None,
        keep_opening_seed: bool = False,
        tiling=None,
        tiled: bool = True,
        applies: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self._operation = operation
        self._document = document
        #: The window's `_set_operation_preview`, or None when nothing is
        #: listening. Keyword-only and defaulting to None so the 3-argument
        #: construction every existing caller uses keeps working unchanged.
        self._preview = preview
        #: Told the Tiled box's axes (or None) on later changes only: the window
        #: applies `tiled_axes()` itself inside its `try`.
        self._tiling = tiling
        self._tiling_reported: tuple[bool, bool] | None = None
        self._tiling_live = False
        #: The selected layers' indices a run covers, or None for the active
        #: one. Only the preview reads it; Preview is offered on the active one.
        self._layers = layers
        #: OK applies these values to `document` (a menu run): only then is
        #: `values_refusal` asked, since a macro step's values may suit another image.
        self._applies = applies
        #: Edited values, seeded from the operation's current ones and never
        #: written back into it until `values()` is read after Accepted.
        self._values: dict = dict(operation.options)
        #: Each seed's value at opening, also its reset target (`_default_for`).
        self._opening: dict = {}
        for option in operation.options_schema():
            if isinstance(option, IntOption) and option.is_built and option.randomize_on_open:
                current = self._values.get(option.name, option.default)
                self._opening[option.name] = (
                    current if keep_opening_seed else fresh_value(option, current, _seed_rng)
                )
        self._values.update(self._opening)
        #: `(option, field)` for every built option, keyed by name: the fields
        #: Restore Defaults may reset and `_apply_option_states` restates. An
        #: unbuilt one is excluded, since its field is never wired at all.
        self._resettable: dict = {}
        #: Each built option's row label, greyed alongside its field.
        self._labels: dict = {}
        self._rows: dict = {}
        #: Each built number's reset button, keyed by option name.
        self.reset_buttons: dict = {}
        #: Names whose field `option_state` currently greys.
        self._greyed: set = set()
        #: Handed to every `stops_histogram` call, so an operation can count
        #: the image once for the dialog's life (it is modal, so the
        #: document cannot change under it).
        self._stops_cache: dict = {}
        self.preview_box = self._make_preview_box()
        #: The operation's preview-only view toggle (`preview_reveal`), or None.
        self.reveal_box = self._make_reveal_box()
        #: The Tiled box, for an operation that tiles and a listening window.
        self.tiling_box = self._make_tiling_box(tiled)
        #: The operation's `dialog_note` above the form, or None.
        note = getattr(operation, "dialog_note", "")
        self.note_label = plain_label(self, note) if note else None

        form = QFormLayout()
        #: The preset row, for an operation that opts in; None otherwise.
        self.preset_row = None
        if getattr(operation, "presets", False):
            from daubed.ui.preset_row import PresetRow

            self.preset_row = PresetRow(
                operation, lambda: dict(self._values), self._apply_preset, self,
                label="Preset", document=document,
            )
            form.addRow(self.preset_row)
        #: One tab per `dialog_sections` entry, or None with no sections.
        self.tabs = None
        self._sections = tuple(getattr(operation, "dialog_sections", ()))
        rows = self._layout_rows(operation, form)
        # Fields that draw the image's levels, handed one count between them.
        wants_histograms: list = []
        units: list = []
        ranges = {
            first: (last, label, unit) for first, last, label, unit in operation.dialog_ranges
        }
        range_ends = {}
        for option, row_form in rows:
            state = operation.option_state_at(option.name, self._values, document)
            editor_option = option
            if (isinstance(option, IndexOption) and option.name in operation.palette_bounded_indices
                    and document is not None and document.palette is not None):
                last = len(document.palette) - 1
                editor_option = replace(option, maximum=min(option.maximum, last))
            field = self._make_field(editor_option, state)
            button = None
            if has_value_reset(option):
                button = ValueResetButton(lambda name=option.name: self._reset_value(name))
                self.reset_buttons[option.name] = button
            if option.name in ranges:
                last, title, unit_text = ranges[option.name]
                row = QWidget()
                pair = QHBoxLayout(row)
                pair.setContentsMargins(0, 0, 0, 0)
                row_form.addRow(title, row)
                label = row_form.labelForField(row)
                label.setBuddy(field)
                range_ends[last] = (row, pair, label, unit_text, button)
                field.setAccessibleName(option.label)
                field.setSizePolicy(QSizePolicy.Fixed, field.sizePolicy().verticalPolicy())
                pair.addWidget(field)
                pair.addWidget(QLabel("to"))
            elif option.name in range_ends:
                row, pair, label, unit_text, first_reset = range_ends[option.name]
                field.setAccessibleName(option.label)
                field.setSizePolicy(QSizePolicy.Fixed, field.sizePolicy().verticalPolicy())
                pair.addWidget(field)
                pair.addWidget(QLabel(unit_text))
                pair.addStretch()
                for reset in (first_reset, button):
                    if reset is not None:
                        pair.addWidget(reset)
            else:
                row = option_row(field, option, button)
                unit = getattr(row, "unit_label", None) or getattr(field, "unit_label", None)
                if unit is not None:
                    units.append(unit)
                row_form.addRow(option.label, row)
                label = row_form.labelForField(row)
                label.setBuddy(field)
            if option.is_built:
                self._resettable[option.name] = (option, field)
                self._labels[option.name] = label
                self._rows[option.name] = row
                _show_tip(field, option.tip)
            else:
                label.setEnabled(field.isEnabled())
            if hasattr(field, "set_undo_keys"):
                field.set_undo_keys(_keybind(parent, "edit-undo"), _keybind(parent, "edit-redo"))
            if option.is_built and hasattr(field, "set_histograms"):
                wants_histograms.append(field)
            if isinstance(option, GradientOption) and pick is not None:
                field.set_pick(pick)
            if isinstance(option, PoolOption) and option.is_built:
                palette = None if document is None else document.palette
                field.set_kind(palette is not None, palette)
        #: The built fields that draw the image's levels (`_count_histograms`).
        self._histogram_fields = wants_histograms
        self._count_histograms()
        align_unit_labels(units)
        #: Why OK would refuse the current values (`values_refusal`), hidden when it would not.
        #: Not `refusal`: subclasses (Threshold, Apply Colormap) keep their own under that name.
        self.values_refusal_label = plain_label(self)
        self.values_refusal_label.setObjectName("values_refusal")
        self.values_refusal_label.hide()
        buttons = self._make_buttons()
        #: The **?** button, explaining each option (`ui/dialog_help.py`).
        self.help_button = install_help_button(
            self,
            buttons,
            self._help_entries,
            title=plain_title(operation.title, operation.name),
            summary=operation.status_tip,
            page=getattr(operation, "help_page", ""),
            find=plain_title(operation.title, operation.name),
        )

        layout = QVBoxLayout(self)
        if self.note_label is not None:
            layout.addWidget(self.note_label)
        layout.addLayout(form)
        if self.tabs is not None:
            layout.addWidget(self.tabs)
        layout.addWidget(self.values_refusal_label)
        if self.tiling_box is not None:
            pair = QHBoxLayout()
            for box in (self.preview_box, self.tiling_box):
                if box is not None:
                    pair.addWidget(box)
            pair.addStretch()
            layout.addLayout(pair)
        elif self.preview_box is not None:
            layout.addWidget(self.preview_box)
        if self.reveal_box is not None:
            layout.addWidget(self.reveal_box)
        layout.addWidget(buttons)

        # Pushed once here, before the dialog is ever shown. The fields open
        # on the operation's last-used values, not on its defaults, so a
        # preview that waited for the first edit would show the unedited
        # image beside controls that already say otherwise, which is the one
        # failure a preview seam must not have.
        self._settle()
        self._tiling_reported = self.tiled_axes()
        self._tiling_live = True

    def _make_buttons(self) -> QDialogButtonBox:
        """OK, Cancel and Restore Defaults, wired. A subclass may offer others."""
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok
            | QDialogButtonBox.Cancel
            | QDialogButtonBox.RestoreDefaults
        )
        self._ok_button = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self._restore_defaults
        )
        return buttons

    def _count_histograms(self) -> None:
        """Hand every field that draws the image's levels one count of them."""
        if not self._histogram_fields or self._document is None:
            return
        # Read off the module rather than imported by name, so a test's
        # spy on `tone_histograms` sees every count there is.
        from daubed.core import histogram

        counts = histogram.tone_histograms(self._document)
        for field in self._histogram_fields:
            field.set_histograms(counts)

    def _make_preview_box(self) -> QCheckBox | None:
        return preview_checkbox(self._operation, self._values, self._document, self._push_preview)

    def _make_tiling_box(self, checked: bool) -> QCheckBox | None:
        if self._tiling is None or self._operation.tiled_preview_axes(self._values) is None:
            return None
        box = QCheckBox("Tiled")
        _show_tip(box, "Show copies of the image around it while this dialog is open, to check "
                       "the seams. Changes only the view.")
        box.setChecked(bool(checked))
        box.toggled.connect(lambda _checked: self._report_tiling())
        return box

    def tiled_axes(self) -> tuple[bool, bool] | None:
        """The axes the Tiled box asks copies on, or None when it is unticked
        or absent."""
        if self.tiling_box is None or not self.tiling_box.isChecked():
            return None
        return self._operation.tiled_preview_axes(self._values)

    def _report_tiling(self) -> None:
        if not self._tiling_live or self._tiling is None:
            return
        axes = self.tiled_axes()
        if axes != self._tiling_reported:
            self._tiling_reported = axes
            self._tiling(axes)

    def _make_reveal_box(self) -> QCheckBox | None:
        """Checked by default, since for its operation it is the only way to
        see the effect; enabled only while Preview is checked."""
        reveal = getattr(self._operation, "preview_reveal", None)
        if reveal is None or self.preview_box is None:
            return None
        label, tip = reveal
        box = QCheckBox(label)
        _show_tip(box, tip)
        box.setChecked(True)
        box.setEnabled(self.preview_box.isChecked())
        box.toggled.connect(lambda _checked: self._push_preview())
        self.preview_box.toggled.connect(box.setEnabled)
        return box

    def _make_field(self, option, state) -> QWidget:
        return field_for_option(
            option,
            state.value,
            lambda value: self._set_value(option.name, value),
            allow_slider=True,
            unit_beside=True,
            disabled_choices=state.disabled_choices,
        )

    def _layout_rows(self, operation, form: QFormLayout) -> list:
        """`(option, form)` in `dialog_order`: the unsectioned options on
        `form`, then each section's on its own tab's form, building
        `self.tabs` when there are sections."""
        forms = {"": form}
        if self._sections:
            self.tabs = QTabWidget(self)
            # A scroll arrow would hide a tab and the mark on it: the dialog grows.
            self.tabs.setUsesScrollButtons(False)
            for title, _names in self._sections:
                page = QWidget()
                page_form = QFormLayout(page)
                page_form.setContentsMargins(*(SECTION_PAGE_MARGIN,) * 4)
                self.tabs.addTab(page, title)
                forms[title] = page_form
        return [
            (option, forms[section])
            for option, section in dialog_order(operation.options_schema(), self._sections)
        ]

    def _help_entries(self) -> tuple:
        """The operation's help entries, each built option's carrying the
        reason its field is greyed at the dialog's current values."""
        entries = []
        reveal = getattr(self._operation, "preview_reveal", None)
        for entry in self._operation.help_entries():
            if self.reveal_box is None and reveal is not None and entry.label == reveal[0]:
                continue  # No Preview here, so no box to explain.
            option = entry.option
            if option is not None and option.name in self._resettable:
                state = self._operation.option_state_at(option.name, self._values, self._document)
                if not state.enabled:
                    entry = entry._replace(reason=state.reason)
            entries.append(entry)
        return tuple(entries)

    def _refresh_section_marks(self) -> None:
        """Mark a tab whose options show a value other than the one their
        default would show, so a preset or a remembered value cannot hide in
        an unopened tab. Shown on both sides: a stored value the document
        coerces back to the default (an indexed image's Multiply, shown as
        Keep) leaves its tab unmarked, and so does a default the document
        coerces (a short palette's Last entry, held to its last index)."""
        if self.tabs is None:
            return
        for index, (title, names) in enumerate(self._sections):
            moved = any(
                self._shown(name, self._values) != self._shown(
                    name,
                    {**self._values, name: self._default_for(name, self._resettable[name][0])},
                )
                for name in names
                if name in self._resettable
            )
            self.tabs.setTabText(index, f"{title}{SECTION_MARK}" if moved else title)

    def _shown(self, name: str, values: dict):
        return self._operation.option_state_at(name, values, self._document).value

    def _default_for(self, name: str, option):
        """`option`'s default in this dialog: a seed's opening draw, or the
        schema `default`."""
        return self._opening.get(name, option.default)

    def _set_value(self, name: str, value) -> None:
        """The single place a field's edit lands, so the preview cannot be
        pushed from some paths and not others.

        The operation's `follow_edit` may move options coupled to `name`.
        Each one that moved is shown in its own field without being reported
        back as an edit, so one edit still pushes exactly one preview.
        """
        self._values[name] = value
        followed = self._operation.follow_edit(dict(self._values), name)
        for other, new in followed.items():
            if other == name or self._values.get(other) == new:
                continue
            self._values[other] = new
            if other in self._resettable:
                # A field with its own undo takes a followed value as one
                # step, so its Undo can take back what another option moved.
                field = self._resettable[other][1]
                getattr(field, "show_value_undoably", field.show_value)(new)
        self._settle()

    def _settle(self) -> None:
        """Everything a moved value refreshes, then one preview: the one tail
        every path that moves a value ends in, so none of them can skip a part."""
        self._apply_option_states()
        self._refresh_layout()
        self._refresh_gradients()
        self._refresh_stops_editors()
        self._refresh_section_marks()
        self._sync_presets()
        self._values_changed()
        self._refresh_refusal()
        self._push_preview()
        self._report_tiling()

    def _values_changed(self) -> None:
        """Called on every settle, before the refusal and the preview: a
        subclass that keeps the values live stores them here."""

    def _refresh_refusal(self) -> None:
        """Show why OK would refuse the current values and grey OK, only
        when OK applies to this image."""
        if not self._applies or self._document is None:
            return
        reason = self._operation.values_refusal(self._document, dict(self._values))
        shown = self.values_refusal_label.isVisibleTo(self)
        if reason != self.values_refusal_label.text() or shown != bool(reason):
            self.values_refusal_label.setText(reason)
            self.values_refusal_label.setVisible(bool(reason))
            if reason:
                grow_to_fit(self)
        self._set_ok_enabled(not reason)

    def _set_ok_enabled(self, enabled: bool) -> None:
        if self._ok_button is not None:
            self._ok_button.setEnabled(enabled)

    def _renew_counts(self) -> None:
        """Count the image's levels again and drop the stops cache, for the
        brush window once the image has moved."""
        self._stops_cache.clear()
        self._count_histograms()
        self._refresh_stops_editors()

    def view_state(self):
        """The current tab's index, or None with no tabs."""
        return None if self.tabs is None else self.tabs.currentIndex()

    def restore_view_state(self, state) -> None:
        """Show tab `state` again, unless this document disables it."""
        tabs = self.tabs
        if tabs is None or not isinstance(state, int):
            return
        if 0 <= state < tabs.count() and tabs.isTabEnabled(state):
            tabs.setCurrentIndex(state)

    def _refresh_layout(self) -> None:
        operation, values, document = self._operation, self._values, self._document
        # Two endpoints share a row: keep it visible if either endpoint is.
        visible_rows = {}
        for name, row in self._rows.items():
            label = self._labels[name]
            visible = operation.dialog_option_visible(name, values, document)
            key = (row, label)
            was_visible, managed = visible_rows.get(key, (False, False))
            visible_rows[key] = (
                was_visible or visible is not False,
                managed or visible is not None,
            )
            if visible is None:
                continue
            field = self._resettable[name][1]
            if field is not row:
                field.setVisible(visible)
            if (button := self.reset_buttons.get(name)) is not None:
                button.setVisible(visible)
        for (row, label), (visible, managed) in visible_rows.items():
            if managed:
                row.setVisible(visible)
                label.setVisible(visible)
        if self.tabs is None:
            return
        reasons = [operation.dialog_section_reason(title, values, document)
                   for title, _names in self._sections]
        if reasons[self.tabs.currentIndex()] and "" in reasons:
            index = reasons.index("")
            self.tabs.setTabEnabled(index, True)
            self.tabs.setCurrentIndex(index)
        for index, reason in enumerate(reasons):
            if self.tabs.isTabEnabled(index) == bool(reason):
                self.tabs.setTabEnabled(index, not reason)
            if self.tabs.tabToolTip(index) != reason:
                self.tabs.setTabToolTip(index, reason)

    def _reset_value(self, name: str) -> None:
        """Put `name` alone back to its default, from its reset button.

        Refused while its field is greyed, so the stored preference behind a
        placeholder survives. Stores the clamped default and shows the field's
        effective value for it (a short palette's Last entry shows its last
        index), even when nothing changed, which replaces uncommitted text.
        Only a change refreshes the rest and pushes a preview.
        """
        if name not in self.reset_buttons:
            return
        if not self._operation.option_state_at(name, self._values, self._document).enabled:
            return
        option, field = self._resettable[name]
        default = option.clamp(self._default_for(name, option))
        changed = self._values.get(name) != default
        self._values[name] = default
        field.show_value(self._shown(name, self._values))
        if changed:
            self._settle()

    def _apply_preset(self, values: dict) -> None:
        """Apply a chosen preset's `values`, which hold only some keys.

        Each held key is set, then `follow_edit` runs for it, but never moves
        a key the preset holds: the preset's own values win. Every moved
        field shows its *effective* value, so an indexed image shows the Keep
        a held "take the gradient's alpha" is coerced to, and takes it as one
        undoable step where the field has its own undo. A key the preset does
        not hold keeps the dialog's value. One preview is pushed.
        """
        held = {name: value for name, value in values.items() if name in self._resettable}
        before = dict(self._values)
        self._values.update(held)
        moved = set(held)
        for name in held:
            followed = self._operation.follow_edit(dict(self._values), name)
            for other, new in followed.items():
                if other in held or self._values.get(other) == new:
                    continue
                self._values[other] = new
                moved.add(other)
        for name in moved:
            # An unchanged field is left alone, so its Undo gains no empty step.
            if name not in self._resettable or before.get(name) == self._values[name]:
                continue
            field = self._resettable[name][1]
            shown = self._operation.option_state_at(name, self._values, self._document).value
            getattr(field, "show_value_undoably", field.show_value)(shown)
        self._settle()

    def _sync_presets(self) -> None:
        if self.preset_row is not None:
            self.preset_row.sync(self._values)

    def _apply_option_states(self) -> None:
        """Restate every built field's enablement, tips and label from
        `option_state` at the dialog's current values.

        **An enabled field's value is never re-shown**, only a greyed one's:
        re-showing on every edit would reset the field being edited (the
        curve editor's mode and style boxes among them). A field coming back
        from grey shows its own entry in `_values` again, and loses the
        reason it carried for its own `tip` again.

        A field's reset button follows its enablement, and its tips are its
        own: named for the default it would show (a greyed field shows a
        placeholder, so that one names `_default_for`), plus the field's
        reason while greyed.
        """
        for name, (option, field) in self._resettable.items():
            state = self._operation.option_state_at(name, self._values, self._document)
            button = self.reset_buttons.get(name)
            if button is not None:
                default = option.clamp(self._default_for(name, option))
                if state.enabled:
                    default = self._shown(name, {**self._values, name: default})
                display_default = format_value(option, default)
                if isinstance(option, IndexOption) and default == field.minimum():
                    display_default = field.specialValueText() or display_default
                button.describe(
                    f"Reset {option.label} to default ({display_default})",
                    "" if state.enabled else state.reason,
                )
                button.setEnabled(state.enabled)
            if not state.enabled:
                self._greyed.add(name)
                field.show_value(state.value)
                _show_tip(field, state.reason)
            elif name in self._greyed:
                self._greyed.discard(name)
                # The effective value, which is `_values[name]` unless the
                # document coerces it (Gradient Map's range on a short palette).
                field.show_value(state.value)
                _show_tip(field, option.tip)
            field.setEnabled(state.enabled)
            self._labels[name].setEnabled(state.enabled)

    def _refresh_gradients(self) -> None:
        """Recompute every live gradient bar from the dialog's current
        values. A static bar is left as built."""
        for option, field in self._resettable.values():
            if (
                isinstance(field, OptionSliderField)
                and field.gradient_name in LIVE_GRADIENTS
            ):
                field.set_gradient(
                    ramp_stops(
                        field.gradient_name, option.minimum, option.maximum, self._values
                    )
                )

    def _refresh_stops_editors(self) -> None:
        """Tell every stops editor how the image goes through its gradient,
        which stop lists it may take instead, and where the image lands on
        it, as the operation's `stops_drawing`, `stops_sources` and
        `stops_histogram` answer at the dialog's values, so this dialog
        never needs to know which options change any of them."""
        operation, values, document = self._operation, self._values, self._document
        for option, field in self._resettable.values():
            if not isinstance(option, GradientOption):
                continue
            drawing = operation.stops_drawing(option.name, values, document)
            field.set_drawing(drawing or RampDrawing())
            field.set_sources(tuple(operation.stops_sources(option.name, values, document)))
            field.set_histogram(
                operation.stops_histogram(option.name, values, document, self._stops_cache)
            )

    def _push_preview(self) -> None:
        """Hand the window what these values would look like, or None.

        The spec is built by `core/preview.py`'s `preview_for`, not here, so
        this dialog and a hand-built one cannot disagree about which layer or
        which selection a preview covers. An operation that implements none
        of the preview hooks yields None and clears, and so does an
        unchecked Preview box.
        """
        if self._preview is None:
            return
        if not previewing(self.preview_box):
            self._preview(None)
            return
        from daubed.core.preview import preview_for

        values = dict(self._values)
        if self.reveal_box is not None and self.reveal_box.isChecked():
            # The preview's copy only: `values()` never carries the key.
            values[PREVIEW_REVEAL] = True
        self._preview(preview_for(self._operation, values, self._document, layers=self._layers))

    def _restore_defaults(self) -> None:
        """Reset every resettable field to its default (`_default_for`).

        `field.show_value` displays the effective default without re-reporting it as an
        edit, so `_values` is set here directly rather than relying on the
        field's own change signal to do it. **Which is exactly why the
        preview has to be pushed by hand afterwards**: no field change signal
        fires on this path, so a preview left to the fields would keep
        showing the values the user just discarded.

        **A document-greyed field is told apart by asking again with no
        document.** Every `option_state` override gates its document rules on
        `document is not None`, so a field greyed with the document but live
        without one is greyed by the document alone and is skipped.
        """
        defaults = {
            name: self._default_for(name, option)
            for name, (option, _f) in self._resettable.items()
        }
        restored = {**self._values, **defaults}
        reset = []
        for name in self._resettable:
            state_at = self._operation.option_state_at
            if (
                not state_at(name, restored, self._document).enabled
                and state_at(name, restored, None).enabled
            ):
                continue
            self._values[name] = defaults[name]
            reset.append(name)
        # Show document-coerced values against the complete restored settings.
        for name in reset:
            field = self._resettable[name][1]
            # A field with its own undo (the curve editor) takes this as one
            # step, so a misclick here does not cost the user their curve.
            getattr(field, "show_value_undoably", field.show_value)(self._shown(name, self._values))
        self._settle()

    def values(self) -> dict:
        """The edited values. Meaningful only after `exec_()` returns
        `QDialog.Accepted`; a cancelled dialog's edits are discarded by the
        caller instead of being read at all."""
        return dict(self._values)


__all__ = ["OperationDialog", "built_values", "preview_checkbox", "previewing"]
