"""The prompt shown when saving to WebP: lossless or lossy, and still or
animated.

**A dedicated dialog, mirroring `JpegSaveDialog`'s shape.** Unlike JPEG,
which is unconditionally lossy, WebP's default is lossless, so the one real
choice here is whether to trade that for a smaller file: a checkbox, not a
combo box, since there are only two states. The quality slider only matters
once Lossy is picked, so it stays hidden until then rather than sitting
there unused.

**The second choice is whether the layers become animation frames**, since a
`.webp` holds either a still or an animation and the extension does not say
which. The checkbox is shown only where there is a choice to make (two or
more layers, or a document carrying animation data) and starts on the same
default the codec uses when nobody asks. The two answers change what the
save loses, so the message is a function of the choice rather than a fixed
string, and is rewritten as the box is toggled.

`MainWindow._confirm_save_losses` only opens this dialog when either wording
has something to say, the same gate every non-JPEG format uses: a truecolour,
single-layer document saved as lossless WebP is bit-exact, so there is
nothing to confirm and no dialog opens at all, matching the way an
equivalent PNG save asks nothing either. A layer stack always has something
to say, flattened or animated.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from daubed.ui.option_fields import OptionSliderField

#: The slider's own range, matching `JpegSaveDialog`'s.
MIN_QUALITY = 1
MAX_QUALITY = 100


class WebpSaveDialog(QDialog):
    """Ask for lossless/lossy (and a quality, once lossy is picked), and
    whether to save the layers as animation frames, alongside the usual
    save-losses confirmation text, before a save that is about to happen."""

    def __init__(
        self,
        message_for: Callable[[bool], str],
        default_quality: int,
        parent: QWidget | None = None,
        *,
        offer_animation: bool = False,
        animate_default: bool = False,
        lossy_default: bool = False,
        codec_default: int | None = None,
    ) -> None:
        # `default_quality` and `lossy_default` are what it opens on, the last
        # answer this session; Restore Defaults puts back lossless at
        # `codec_default`.
        super().__init__(parent)
        self.setWindowTitle("Save as WebP")
        self._message_for = message_for
        self._codec_default = default_quality if codec_default is None else codec_default

        layout = QVBoxLayout(self)

        self.message_label = QLabel(message_for(animate_default))
        self.message_label.setWordWrap(True)
        layout.addWidget(self.message_label)

        self.animate_check = QCheckBox("Save layers as &animation frames, bottom layer first")
        self.animate_check.setChecked(animate_default)
        self.animate_check.setVisible(offer_animation)
        self.animate_check.toggled.connect(self._relabel)
        layout.addWidget(self.animate_check)

        self.lossy_check = QCheckBox("&Lossy (smaller file, does not keep exact colour)")
        layout.addWidget(self.lossy_check)

        self.quality_label = QLabel("&Quality:")
        self.quality_field = OptionSliderField(MIN_QUALITY, MAX_QUALITY, parent=self)
        self.quality_field.setValue(default_quality)
        self.quality_label.setBuddy(self.quality_field.spin)
        layout.addWidget(self.quality_label)
        layout.addWidget(self.quality_field)
        self.quality_label.setVisible(False)
        self.quality_field.setVisible(False)
        self.lossy_check.toggled.connect(self.quality_label.setVisible)
        self.lossy_check.toggled.connect(self.quality_field.setVisible)
        self.lossy_check.toggled.connect(self._refit)
        self.lossy_check.setChecked(lossy_default)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(buttons)

    def restore_defaults(self) -> None:
        """Lossless at the codec's quality. The animation choice is this
        document's own, so it stays."""
        self.lossy_check.setChecked(False)
        self.quality_field.setValue(self._codec_default)

    def _relabel(self, animate: bool) -> None:
        self.message_label.setText(self._message_for(animate))
        self._refit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fit_height(grow_only=False)

    def _refit(self, *_args) -> None:
        """`_fit_height` for a change made while the dialog is open."""
        self._fit_height(grow_only=True)

    def _fit_height(self, *, grow_only: bool) -> None:
        """Make the dialog as tall as its contents need at its width.

        Qt sizes a dialog once, as it opens, and later only grows it to the
        layout's minimum, which counts a word-wrapped label at its shortest
        rather than at the lines its text wraps to. So a longer wording, or
        the quality row appearing, squeezed the message and cut its last line
        off (measured 30px of a 106px message in a 184px-tall dialog).

        **Exact as it opens, grow-only after**: a toggle never shrinks it, so
        a height the user dragged it to survives ticking Lossy or the
        animation box. Opening exact means it starts with no slack to shed.
        """
        if not self.isVisible():
            return
        layout = self.layout()
        layout.activate()
        height = layout.totalHeightForWidth(self.width())
        if grow_only:
            height = max(self.height(), height)
        self.resize(self.width(), height)

    def lossless(self) -> bool:
        return not self.lossy_check.isChecked()

    def quality(self) -> int:
        return self.quality_field.value()

    def animated(self) -> bool:
        """Whether to save the layers as animation frames. The default the
        dialog was opened with when the checkbox is not offered."""
        return self.animate_check.isChecked()
