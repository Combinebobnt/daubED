"""Style Transfer's dialog: pick a style source, set the quilt, preview, apply.

The source is another open image or another layer, taken as a snapshot when
it is chosen and held from then on: Preview and OK use that copy whatever
happens to the image it came from. A failed or cancelled load keeps the
earlier choice.

**The dialog holds one render per source and settings**, and hands that same
object to the window on OK, so a preview that has finished is what gets
applied, with no second quilt. Toggling Preview does not replace it.

**Preview starts off above `PREVIEW_BLOCKS_LIMIT` patches.** A quilt cannot
follow a slider at that size (about 0.6 ms a patch on the machine it was
measured on, so a 512 square image is twenty seconds and a 2048 square one
five minutes), and the line under the options says so rather than leaving a
box unchecked for no stated reason.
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
from daubed.ops.style_transfer import (
    DESCRIPTION,
    OPTIONS,
    TRUECOLOUR_ONLY_REASON,
    Settings,
    estimate_blocks,
    patch_refusal,
    settings_from,
    source_refusal,
    style_transfer_render,
)
from daubed.ui.dialog_help import install_help_button, option_tooltip
from daubed.ui.dialog_layout import grow_to_fit, plain_label
from daubed.ui.option_fields import field_for_option
from daubed.ui.source_combo import LOAD_FAILED, SourceCombo, load_source

#: Patches a first preview may cost and still start switched on: about 3 s.
PREVIEW_BLOCKS_LIMIT = 4000

SOURCE_TIP = (
    "The image or layer whose texture is copied. Another open image is read "
    "as it looks; a layer is read as it is stored."
)

#: The help book page and the text its link jumps to.
HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = "Effects > Stylize > Style Transfer"
HELP_SUMMARY = (
    "Rebuild the active layer out of small patches copied from another image, "
    "so it keeps its shapes and takes on that image's texture."
)
#: Options an indexed image cannot use: each would need in-between colours.
TRUECOLOUR_ONLY = ("colours", "strength")


def _help_entries():
    entries = [
        ("Applies to", "The active layer's visible pixels, inside the selection if there "
         "is one. Fully transparent pixels are never written or copied, and a "
         "truecolour pixel keeps its own alpha. On an indexed image only palette "
         "indices are copied, so the source must use the same palette, a pixel given a "
         "partly transparent palette entry takes that entry's transparency, and Colours "
         "and Strength are unavailable."),
        ("Source", SOURCE_TIP),
    ]
    entries += [(option.label, option.tip) for option in OPTIONS]
    entries.append(("Preview", "Show the result on the canvas before pressing OK. Off to "
                    "begin with on a large image, where it takes a while."))
    return tuple(entries)


class StyleTransferDialog(QDialog):
    """`sources` are `SourceChoice` rows; `preview(spec)` shows or clears the
    canvas preview; `settings` is what the dialog opens on."""

    def __init__(
        self, document, parent=None, *, preview, sources=(), settings: Settings | None = None
    ):
        super().__init__(parent)
        self.setWindowTitle(DESCRIPTION)
        self._document = document
        self._preview = preview
        self._values = {
            option.name: getattr(settings or Settings(), option.name) for option in OPTIONS
        }
        self._snapshot = None
        self._render = None
        self._spec = None
        self.fields: dict[str, QWidget] = {}
        indexed = document.palette is not None

        self.source = SourceCombo(sources, self)
        self.source.setObjectName("source")
        self.source.setAccessibleName("Source")
        self.source.setToolTip(option_tooltip(SOURCE_TIP))
        self.source.setStatusTip(SOURCE_TIP)
        self.source.chosen.connect(self._choose)

        form = QFormLayout()
        form.addRow("&Source", self.source)
        for option in OPTIONS:
            field = field_for_option(
                option, self._values[option.name],
                lambda value, name=option.name: self._edit(name, value),
                allow_slider=True, unit_beside=True,
            )
            field.setObjectName(option.name)
            field.setAccessibleName(option.label)
            tip = option.tip
            if indexed and option.name in TRUECOLOUR_ONLY:
                field.setEnabled(False)
                tip = TRUECOLOUR_ONLY_REASON
            field.setToolTip(option_tooltip(tip))
            field.setStatusTip(tip)
            self.fields[option.name] = field
            form.addRow(option.label, field)

        self.refusal = plain_label(self)
        self.refusal.setObjectName("refusal")
        self.refusal.hide()
        self.estimate = plain_label(self)
        self.estimate.setObjectName("estimate")
        self.preview_box = QCheckBox("Preview", self)
        self.preview_box.setChecked(self._blocks() <= PREVIEW_BLOCKS_LIMIT)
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
        layout.addWidget(self.estimate)
        layout.addStretch()
        layout.addWidget(self.preview_box)
        layout.addWidget(buttons)
        self._settle()

    def settings(self) -> Settings:
        return settings_from(self._values)

    def render(self):
        """The render for the chosen source at the current settings, the one
        the preview has been showing, or None when there is nothing to apply."""
        return self._render

    def _blocks(self) -> int:
        document = self._document
        rect = document.rect
        if document.selection is not None:
            rect = document.selection.bounds.intersect(rect)
        settings = self.settings()
        return estimate_blocks(rect, settings.patch_size, settings.passes)

    def _choose(self, source) -> None:
        if source is None:
            return
        snapshot, why = load_source(self.source, source, self)
        if snapshot is None:
            if why:
                self.refusal.setText(why)
                self.refusal.show()
                grow_to_fit(self)
            return
        self._snapshot = snapshot
        self._settle()

    def _edit(self, name: str, value) -> None:
        self._values[name] = value
        self._settle()

    def _settle(self) -> None:
        settings = self.settings()
        snapshot = self._snapshot
        reason = ""
        if snapshot is not None:
            reason = (source_refusal(self._document, snapshot)
                      or patch_refusal(snapshot, settings.patch_size))
        self.refusal.setText(reason)
        self.refusal.setVisible(bool(reason))
        ready = snapshot is not None and not reason
        self._ok.setEnabled(ready)

        blocks = self._blocks()
        text = f"About {blocks} patches."
        if blocks > PREVIEW_BLOCKS_LIMIT and not self.preview_box.isChecked():
            text += " Preview is off because an image this size takes a while to rebuild."
        self.estimate.setText(text)

        if not ready:
            self._render = self._spec = None
        elif (self._render is None or self._render.snapshot is not snapshot
              or self._render.settings != settings):
            self._render = style_transfer_render(self._document, snapshot, settings)
            # One spec per render: the canvas compares by identity, and a
            # fresh spec over the same render would restart a running quilt.
            self._spec = WindowPreview(
                self._document.active_layer.uid, self._render, self._document.selection,
            )
        self._preview(self._spec if self.preview_box.isChecked() else None)
        # A refusal appearing while open would squeeze every row above it.
        grow_to_fit(self)

    def accept(self) -> None:
        if self._render is None:
            return
        super().accept()


__all__ = [
    "HELP_FIND",
    "LOAD_FAILED",
    "PREVIEW_BLOCKS_LIMIT",
    "StyleTransferDialog",
]
