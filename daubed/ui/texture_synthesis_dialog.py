"""Synthesise Texture's dialog: size, patch and tiling, with a preview.

**The sample is taken once, when the dialog opens.** The dialog is modal, so
the layer cannot change under it, and every preview and OK quilt the same
arrays.

**The preview is the result itself, built off the GUI thread.** The output
is a new image rather than an edit of this one, so there is nothing on the
canvas to show it over; the dialog holds its own picture and drives a
`preview_worker` executor itself. A new request cancels the
running one, and the worker keeps only the latest pending request, so a
slider drag is never queued behind itself. Accept and reject cancel and
join the worker before the dialog goes, or a quilt left running would keep
a core busy for nothing. A finished preview at the settings OK is pressed
with is handed back as the result, so it is never quilted twice, even when
its delivery is still queued. One still running is cancelled rather than
waited for: the wait would block the GUI thread with no Cancel, where the
window's own run has a progress bar. The worker is the window's, passed in,
since an executor's thread lives as long as the executor does.

**Preview starts off above `PREVIEW_SECONDS_LIMIT`**, from the same time
estimate the dialog shows, and the estimate line says why it is off rather
than leaving a box unchecked for no stated reason.

**Show tiled** draws the result two by two, so a seam across a tiled edge is
visible before OK; it is only offered when some axis tiles.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from daubed.core.geometry import Size
from daubed.core.progress import Cancelled, CancelToken
from daubed.ops.texture_synthesis import (
    DESCRIPTION,
    OPTIONS,
    TILE_NONE,
    Settings,
    estimate,
    layout_refusal,
    patch_refusal,
    sample_from,
    settings_from,
    synthesis_refusal,
    synthesise_document,
)
from daubed.render.buffers import ArgbBuffer, pack_premultiplied
from daubed.ui import preview_worker
from daubed.ui.dialog_help import install_help_button, option_tooltip
from daubed.ui.dialog_layout import grow_to_fit, plain_label
from daubed.ui.option_fields import field_for_option

#: Estimated seconds a first preview may cost and still start switched on.
PREVIEW_SECONDS_LIMIT = 2.0
#: The preview picture's side, in screen pixels.
PREVIEW_BOX = 256

PREVIEW_OFF_NOTE = "Preview is off because a texture this size takes a while."
PREVIEW_FAILED = "The preview could not be built."
SHOW_TILED_TIP = "Draw the result two by two, so a seam across a tiled edge would show."

#: The help book page and the text its link jumps to.
HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = "Effects > Texture > Synthesise Texture"
HELP_SUMMARY = (
    "Grow a new image of any size from a sample of this one, by copying "
    "overlapping patches of it and joining them where they agree. "
    "Optionally tileable."
)


def _help_entries():
    entries = [
        ("Sample", "The active layer's visible pixels, inside the selection if there is "
         "one, at most 256 x 256. The result is a new image; this one is not changed. "
         "On an indexed image only palette indices are copied, so the new image uses "
         "the same palette."),
    ]
    entries += [(option.label, option.tip) for option in OPTIONS]
    entries.append(("Show tiled", SHOW_TILED_TIP))
    entries.append(("Preview", "Build the result as the settings change. Off to begin "
                    "with when it would take a while."))
    return tuple(entries)


def describe_seconds(seconds: float) -> str:
    """A rough duration, as the estimate line words it."""
    if seconds < 1:
        return "Under a second."
    if seconds < 90:
        return f"About {round(seconds)} seconds."
    return f"About {round(seconds / 60)} minutes."


def preview_image(pixels: np.ndarray, palette, tiled: bool, box: int = PREVIEW_BOX):
    """A `QPixmap` of `pixels` (indices or RGBA), two by two when `tiled`:
    enlarged by a whole factor when it fits `box`, shrunk smoothly when not."""
    if tiled:
        pixels = np.tile(pixels, (2, 2) + (1,) * (pixels.ndim - 2))
    packed = palette.lut_premul[pixels] if palette is not None else pack_premultiplied(pixels)
    height, width = packed.shape[:2]
    buffer = ArgbBuffer(Size(width, height))
    buffer.array[...] = packed
    longest = max(width, height)
    if longest <= box:
        factor = box // longest
        image = buffer.image.scaled(width * factor, height * factor, Qt.IgnoreAspectRatio,
                                    Qt.FastTransformation)
    else:
        image = buffer.image.scaled(box, box, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    # A copy: `buffer` dies with this call and its image views numpy memory.
    return QPixmap.fromImage(image.copy())


class TextureSynthesisDialog(QDialog):
    """`settings` is what the dialog opens on; `executor` replaces the
    preview worker (tests pass the synchronous one)."""

    def __init__(self, document, parent=None, *, settings: Settings | None = None, executor=None):
        super().__init__(parent)
        self.setWindowTitle(DESCRIPTION)
        self._document = document
        self._sample = sample_from(document)
        self._sample_reason = synthesis_refusal(document, self._sample)
        self._values = {
            option.name: getattr(settings or Settings(), option.name) for option in OPTIONS
        }
        self._executor = executor if executor is not None else preview_worker.default_executor()
        self._token: CancelToken | None = None
        self._requested: Settings | None = None
        self._finished: tuple[Settings, object] | None = None
        # Written by the worker when the latest build completes; read after the join on OK.
        self._built: dict = {}
        self.fields: dict[str, QWidget] = {}

        self.picture = QLabel(self)
        self.picture.setObjectName("picture")
        self.picture.setAlignment(Qt.AlignCenter)
        self.picture.setMinimumSize(PREVIEW_BOX, PREVIEW_BOX)

        form = QFormLayout()
        for option in OPTIONS:
            field = field_for_option(
                option, self._values[option.name],
                lambda value, name=option.name: self._edit(name, value),
                allow_slider=True, unit_beside=True,
            )
            field.setObjectName(option.name)
            field.setAccessibleName(option.label)
            field.setToolTip(option_tooltip(option.tip))
            field.setStatusTip(option.tip)
            self.fields[option.name] = field
            form.addRow(option.label, field)

        self.show_tiled = QCheckBox("Show &tiled", self)
        self.show_tiled.setToolTip(option_tooltip(SHOW_TILED_TIP))
        self.show_tiled.setChecked(True)
        self.show_tiled.toggled.connect(lambda _checked: self._paint())

        self.refusal = plain_label(self)
        self.refusal.setObjectName("refusal")
        self.refusal.hide()
        self.estimate = plain_label(self)
        self.estimate.setObjectName("estimate")
        self.preview_box = QCheckBox("Preview", self)
        self.preview_box.setChecked(self._seconds() <= PREVIEW_SECONDS_LIMIT)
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
        layout.addWidget(self.picture)
        layout.addWidget(self.show_tiled)
        layout.addLayout(form)
        layout.addWidget(self.refusal)
        layout.addWidget(self.estimate)
        layout.addStretch()
        layout.addWidget(self.preview_box)
        layout.addWidget(buttons)
        self._settle()

    def settings(self) -> Settings:
        return settings_from(self._values)

    def finished_result(self):
        """The previewed document if it was built at the current settings, else None."""
        if self._finished is not None and self._finished[0] == self.settings():
            return self._finished[1]
        return None

    def _reason(self, settings: Settings) -> str:
        return (self._sample_reason or patch_refusal(self._sample, settings.patch_size)
                or layout_refusal(settings))

    def _seconds(self) -> float:
        settings = self.settings()
        if self._reason(settings):
            return 0.0
        return estimate(self._sample, settings)[1]

    def _edit(self, name: str, value) -> None:
        self._values[name] = value
        self._settle()

    def _settle(self) -> None:
        settings = self.settings()
        reason = self._reason(settings)
        self.refusal.setText(reason)
        self.refusal.setVisible(bool(reason))
        self._ok.setEnabled(not reason)
        self.show_tiled.setEnabled(settings.tile != TILE_NONE)

        seconds = 0.0 if reason else estimate(self._sample, settings)[1]
        text = "" if reason else describe_seconds(seconds)
        if not reason and seconds > PREVIEW_SECONDS_LIMIT and not self.preview_box.isChecked():
            text += " " + PREVIEW_OFF_NOTE
        self.estimate.setText(text)
        self.estimate.setVisible(bool(text))

        if reason or not self.preview_box.isChecked() or self.finished_result() is not None:
            # Back on finished settings, a build for others must not land over them.
            self._cancel_running()
            self._requested = None
        elif self._requested != settings:
            self._request(settings)
        self._paint()
        # A refusal appearing while open would squeeze every row above it.
        grow_to_fit(self)

    def _request(self, settings: Settings) -> None:
        self._cancel_running()
        token = CancelToken()
        self._token = token
        self._requested = settings
        document, sample = self._document, self._sample
        built = self._built = {}

        def build():
            built["result"] = synthesise_document(document, settings, sample=sample)
            return built["result"]

        def done(result, error) -> None:
            if token is not self._token:
                return
            self._token = None
            if error is None:
                self._finished = (settings, result)
                self._paint()
            elif not isinstance(error, Cancelled):
                self.picture.setText(PREVIEW_FAILED)

        self._executor.submit(build, token, done)

    def _cancel_running(self) -> None:
        if self._token is not None:
            self._token.cancel()
            self._token = None

    def _paint(self) -> None:
        # The last finished result stays up while a newer one builds, so a
        # slider drag does not flash an empty box at every step.
        showing = self.preview_box.isChecked() and not self.refusal.text()
        result = self._finished[1] if showing and self._finished is not None else None
        if result is None:
            self.picture.setPixmap(QPixmap())
            return
        tiled = self.show_tiled.isChecked() and self.show_tiled.isEnabled()
        self.picture.setPixmap(preview_image(result.layers[0].pixels, result.palette, tiled))

    def _stop_worker(self) -> None:
        self._cancel_running()
        self._executor.cancel_and_join()

    def accept(self) -> None:
        settings = self.settings()
        if self._reason(settings):
            return
        self._stop_worker()
        # A build at these settings that finished before its delivery ran is still the result.
        if self._requested == settings and "result" in self._built:
            self._finished = (settings, self._built["result"])
        super().accept()

    def reject(self) -> None:
        self._stop_worker()
        super().reject()


__all__ = [
    "HELP_FIND",
    "PREVIEW_BOX",
    "PREVIEW_OFF_NOTE",
    "PREVIEW_SECONDS_LIMIT",
    "TextureSynthesisDialog",
    "describe_seconds",
    "preview_image",
]
