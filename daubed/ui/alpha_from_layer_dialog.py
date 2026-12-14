"""An explicit, document-local donor choice, not a portable operation preset.

Reopens on the last accepted channel, and on the last source layer while
this image still has it (`remembered=`, matched by layer uid).
"""

from dataclasses import dataclass

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel

from daubed.core.preview import WindowPreview
from daubed.ops.kernel import EdgeBehaviour, kernel_preview
from daubed.ops.luma_alpha import alpha_from_layer_kernel


@dataclass(frozen=True)
class AlphaSourceAnswer:
    """What Alpha from Layer was accepted with."""

    source_uid: int | None
    mode: str


class AlphaFromLayerDialog(QDialog):
    def __init__(self, document, target, resolve_source, parent, *, preview, remembered=None):
        super().__init__(parent)
        self.setWindowTitle("Alpha from Layer")
        self._resolve_source = resolve_source
        self._preview = preview
        self._document = document
        self._target_uid = target.uid

        self.source = QComboBox(self)
        self.source.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.source.setMinimumContentsLength(24)
        self.source.addItem("Choose a source layer")
        size = len(document.layers)
        for pos, layer in enumerate(reversed(document.layers), start=1):
            if layer.uid != target.uid:
                self.source.addItem(f"{pos} of {size}: {layer.name}", layer.uid)
        self.source.model().item(0).setEnabled(False)
        self.mode = QComboBox(self)
        self.mode.addItem("Alpha", "alpha")
        self.mode.addItem("Luma", "luma")
        self.mode.setToolTip(
            "Alpha copies the source's stored alpha. Luma multiplies it by brightness. "
            "Both ignore the layer's opacity slider."
        )
        self.preview_box = QCheckBox("Preview", self)
        self.preview_box.setChecked(True)
        self.refusal = QLabel(self)
        self.refusal.setTextFormat(Qt.PlainText)
        self.refusal.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults,
            self,
        )
        self._ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        if remembered is not None:
            # The target is never in the list, and a deleted layer is not found.
            index = self.source.findData(remembered.source_uid)
            if remembered.source_uid is not None and index > 0:
                self.source.setCurrentIndex(index)
            self.mode.setCurrentIndex(max(0, self.mode.findData(remembered.mode)))

        layout = QFormLayout(self)
        label = QLabel(target.name, self)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        layout.addRow("Target:", label)
        layout.addRow("&Source:", self.source)
        layout.addRow("&Channel:", self.mode)
        layout.addRow(self.refusal)
        layout.addRow(self.preview_box)
        layout.addRow(buttons)
        self.source.currentIndexChanged.connect(self._settle)
        self.mode.currentIndexChanged.connect(self._settle)
        self.preview_box.toggled.connect(self._settle)
        self._settle()

    def values(self):
        return self.source.currentData(), self.mode.currentData()

    def answer(self) -> AlphaSourceAnswer:
        return AlphaSourceAnswer(*self.values())

    def restore_defaults(self) -> None:
        """No source, Alpha. Widgets only: the memory moves on OK."""
        self.source.setCurrentIndex(0)
        self.mode.setCurrentIndex(0)

    def _settle(self):
        uid, mode = self.values()
        source, reason = self._resolve_source(uid)
        self._ok.setEnabled(source is not None)
        self.refusal.setText(reason if uid is not None else "")
        self.refusal.setVisible(uid is not None and bool(reason))
        spec = None
        if source is not None and self.preview_box.isChecked():
            kernel = alpha_from_layer_kernel(source.pixels, mode)
            render = kernel_preview(self._document, kernel, radius=0, edge=EdgeBehaviour.CLAMP)
            spec = WindowPreview(self._target_uid, render, self._document.selection, pointwise=True)
        self._preview(spec)
        return source is not None

    def accept(self):
        uid, _mode = self.values()
        source, _reason = self._resolve_source(uid)
        if source is None:
            self._settle()
            return
        super().accept()
