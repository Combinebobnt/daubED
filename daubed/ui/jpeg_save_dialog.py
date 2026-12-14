"""The quality prompt shown when saving to JPEG, and to AVIF.

**A dedicated dialog, not `QMessageBox.question`.** Every other save-losses
confirmation is a plain modal, because there is nothing to ask beyond
Save/Cancel; JPEG is the first format where the user has a real choice to
make, a compression quality, and a `QMessageBox` has nowhere to put one.
`MainWindow._confirm_save_losses` builds the same loss message either way
(`_save_losses_message`), and only picks this dialog over the plain one when
the target is JPEG or AVIF. AVIF reuses it rather than getting its own
because its shape is exactly JPEG's: always lossy, one quality slider, so
only the window title differs.

Modal and applied once on Accept, the same shape `GeometryDialog` and
`OperationDialog` already use: `quality()` is read back only after `exec_()`
returns `Accepted`, so a Cancel discards a half-dragged slider rather than
needing anything undone.

`default_quality` is what it opens on, the last quality chosen in this
session or the codec's default; Restore Defaults puts back `codec_default`.
"""

from __future__ import annotations

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from daubed.ui.option_fields import OptionSliderField

#: The slider's own range. JPEG quality is conventionally 1-100; Pillow
#: clips outside it anyway, but a bounded slider is honest about what moving
#: it can do. AVIF would also take 0, which is not worth a second range.
MIN_QUALITY = 1
MAX_QUALITY = 100


class JpegSaveDialog(QDialog):
    """Ask for a JPEG (or AVIF) quality alongside the usual save-losses
    confirmation text, before a save that is about to happen."""

    def __init__(
        self,
        message: str,
        default_quality: int,
        parent: QWidget | None = None,
        title: str = "Save as JPEG",
        *,
        codec_default: int | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._codec_default = default_quality if codec_default is None else codec_default

        layout = QVBoxLayout(self)

        label = QLabel(message)
        label.setWordWrap(True)
        layout.addWidget(label)

        quality_label = QLabel("&Quality:")
        self.quality_field = OptionSliderField(MIN_QUALITY, MAX_QUALITY, parent=self)
        self.quality_field.setValue(default_quality)
        quality_label.setBuddy(self.quality_field.spin)
        layout.addWidget(quality_label)
        layout.addWidget(self.quality_field)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(buttons)

    def restore_defaults(self) -> None:
        self.quality_field.setValue(self._codec_default)

    def quality(self) -> int:
        return self.quality_field.value()
