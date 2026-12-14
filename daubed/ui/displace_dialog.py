"""Displace by Map's dialog: pick the map, set the amounts, preview, apply.

The map is another open image or another layer, taken as a snapshot when it
is chosen and held from then on: Preview and OK use that copy whatever
happens to the image it came from. A failed or cancelled load keeps the
earlier choice.

**The fields are rebuilt only when the map or how it is read changes**, not
on every amount: they are the one map-sized step. **One preview spec per map
and settings**, since the canvas compares specs by identity and a fresh one
over the same request would restart the render.

**`source_key` reopens on a remembered source**: the row that reads that
object is selected and loaded again, so the map is read as it is now, which
is what lets a map layer be rolled between two runs.
"""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QVBoxLayout,
    QWidget,
)

from daubed.core.preview import WindowPreview
from daubed.ops.displace import (
    DESCRIPTION,
    OPTIONS,
    Settings,
    displace_warp,
    map_fields,
    settings_from,
)
from daubed.ops.distort import distort_option_state
from daubed.ops.warp import warp_preview
from daubed.ui.dialog_help import install_help_button, option_tooltip
from daubed.ui.dialog_layout import grow_to_fit, plain_label
from daubed.ui.option_fields import field_for_option
from daubed.ui.source_combo import SourceCombo, load_source

SOURCE_TIP = (
    "The image or layer whose values say how far each pixel moves. Another open "
    "image is read as it looks; a layer is read as it is stored."
)

#: The help book page and the text its link jumps to.
HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = "Effects > Distort > Displace by Map"
HELP_SUMMARY = (
    "Shift the active layer's pixels by amounts read from another image, the "
    "map: light areas move one way, dark areas the other."
)


def _help_entries():
    entries = [
        ("Applies to", "The active layer, inside the selection if there is one. Pixels "
         "are moved, never recoloured: an indexed image keeps its exact palette "
         "indices, and the map may be on any palette."),
        ("Map", SOURCE_TIP),
    ]
    entries += [(option.label, option.tip) for option in OPTIONS]
    entries.append(("Preview", "Show the result on the canvas before pressing OK."))
    return tuple(entries)


class DisplaceDialog(QDialog):
    """`sources` are `SourceChoice` rows; `preview(spec)` shows or clears the
    canvas preview; `settings` and `source_key` are what the dialog opens on."""

    def __init__(self, document, parent=None, *, preview, sources=(),
                 settings: Settings | None = None, source_key=None):
        super().__init__(parent)
        self.setWindowTitle(DESCRIPTION)
        self._document = document
        self._preview = preview
        self._values = {
            option.name: getattr(settings or Settings(), option.name) for option in OPTIONS
        }
        self._snapshot = None
        self._source = None
        self._fields = None
        self._fields_of = None
        self._warp = None
        self._warp_of = None
        self._spec = None
        self.fields: dict[str, QWidget] = {}
        palette = document.palette

        self.source = SourceCombo(sources, self)
        self.source.setObjectName("source")
        self.source.setAccessibleName("Map")
        self.source.setToolTip(option_tooltip(SOURCE_TIP))
        self.source.setStatusTip(SOURCE_TIP)
        self.source.chosen.connect(self._choose)

        form = QFormLayout()
        form.addRow("&Map", self.source)
        for option in OPTIONS:
            # The shared Distort rules: Sampling greys on an indexed image,
            # and Transparent is refused on a palette with no clear entry.
            state = distort_option_state(option.name, self._values[option.name], palette)
            field = field_for_option(
                option, state.value,
                lambda value, name=option.name: self._edit(name, value),
                allow_slider=True, unit_beside=True, disabled_choices=state.disabled_choices,
            )
            field.setObjectName(option.name)
            field.setAccessibleName(option.label)
            field.setEnabled(state.enabled)
            tip = option.tip if state.enabled else state.reason
            field.setToolTip(option_tooltip(tip))
            field.setStatusTip(tip)
            self.fields[option.name] = field
            form.addRow(option.label, field)

        self.refusal = plain_label(self)
        self.refusal.setObjectName("refusal")
        self.refusal.hide()
        self.preview_box = QCheckBox("Preview", self)
        self.preview_box.setChecked(True)
        self.preview_box.toggled.connect(lambda _checked: self._settle())

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self._ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.help_button = install_help_button(
            self, buttons, _help_entries, title=DESCRIPTION, summary=HELP_SUMMARY,
            page=HELP_PAGE, find=HELP_FIND,
        )

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.refusal)
        layout.addStretch()
        layout.addWidget(self.preview_box)
        layout.addWidget(buttons)
        remembered = self.source.select(source_key)
        if remembered is None:
            self._settle()
        else:
            self._choose(remembered)

    def settings(self) -> Settings:
        return settings_from(self._values)

    def warp(self):
        """The request for the chosen map at the current settings, the one the
        preview has been showing, or None while no map is chosen."""
        return self._warp

    def source_key(self):
        """What the chosen row reads, for reopening on it, or None."""
        return None if self._source is None else self._source.key

    def _choose(self, source) -> None:
        if source is None:
            return
        snapshot, why = load_source(self.source, source, self)
        if snapshot is None:
            self.refusal.setText(why)
            self.refusal.setVisible(bool(why))
            self._settle()
            return
        self.refusal.hide()
        self._snapshot, self._source = snapshot, source
        self._settle()

    def _edit(self, name: str, value) -> None:
        self._values[name] = value
        # A failed load's line has been read by now; the kept map still applies.
        self.refusal.hide()
        self._settle()

    def _settle(self) -> None:
        settings = self.settings()
        snapshot = self._snapshot
        self._ok.setEnabled(snapshot is not None)
        if snapshot is None:
            self._warp = self._spec = None
        else:
            if self._fields_of is None or self._fields_of[0] is not snapshot \
                    or self._fields_of[1] != settings.channels:
                self._fields = map_fields(snapshot, settings.channels)
                # The snapshot itself, not its id: a freed one's id is reused.
                self._fields_of = (snapshot, settings.channels)
                self._warp_of = None
            if self._warp_of != settings:
                document = self._document
                self._warp = displace_warp(document, self._fields, settings)
                self._warp_of = settings
                self._spec = WindowPreview(
                    document.active_layer.uid, warp_preview(document, self._warp),
                    document.selection, pointwise=True,
                )
        self._preview(self._spec if self.preview_box.isChecked() else None)
        # A failed load's line appearing while open would squeeze the rows.
        grow_to_fit(self)

    def accept(self) -> None:
        if self._warp is None:
            return
        super().accept()


__all__ = ["HELP_FIND", "DisplaceDialog"]
