"""One-shot mouse and keyboard capture for sampling behind a modal dialog.

Qt normally drops input aimed at the blocked canvas. On X11 a native grab
instead routes it to the dialog's window; Wayland does not, and other
platforms are unverified. Use QWindow's checked grab calls: QWidget's
grabber bookkeeping can claim a grab even when the platform refused it.
"""

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtGui import QGuiApplication

GRAB_FAILED = "Could not start the pick. Try again."
PICK_CANCELLED = "Pick cancelled."
PICK_MISSED = "Click a pixel in the image."


def picking_supported() -> bool:
    return QGuiApplication.platformName() == "xcb"


class ModalPickGrab(QObject):
    """Report one global point, or None on cancel, after releasing capture."""

    def __init__(self, owner, finished) -> None:
        super().__init__(owner)
        self._owner = owner
        self._finished = finished
        self._window = None

    @property
    def active(self) -> bool:
        return self._window is not None

    def start(self) -> bool:
        if self.active:
            return True
        if not picking_supported() or not self._owner.isVisible() or not self._owner.isEnabled():
            return False
        shell = self._owner.window()
        window = shell.windowHandle()
        if window is None or not window.setMouseGrabEnabled(True):
            return False
        if not window.setKeyboardGrabEnabled(True):
            window.setMouseGrabEnabled(False)
            return False
        self._shell, self._window = shell, window
        window.installEventFilter(self)
        shell.installEventFilter(self)
        if shell is not self._owner:
            self._owner.installEventFilter(self)
        QGuiApplication.setOverrideCursor(Qt.CrossCursor)
        return True

    def cancel(self) -> None:
        if self.active:
            self._finish(None)

    def _finish(self, point) -> None:
        window, self._window = self._window, None
        window.removeEventFilter(self)
        self._shell.removeEventFilter(self)
        if self._shell is not self._owner:
            self._owner.removeEventFilter(self)
        window.setKeyboardGrabEnabled(False)
        window.setMouseGrabEnabled(False)
        QGuiApplication.restoreOverrideCursor()
        # Nothing in the sampler can strand native grabs, even an exception.
        self._finished(point)

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind in (QEvent.Hide, QEvent.Close, QEvent.WindowDeactivate):
            self.cancel()
        elif kind == QEvent.ActivationChange and not self._shell.isActiveWindow():
            self.cancel()
        elif kind == QEvent.EnabledChange and not self._owner.isEnabled():
            self.cancel()
        elif kind in (QEvent.KeyPress, QEvent.KeyRelease, QEvent.ShortcutOverride):
            # Consume Escape before QDialog can reject, and suppress shortcuts while armed.
            event.accept()
            if kind == QEvent.KeyPress and event.key() == Qt.Key_Escape:
                self.cancel()
            return True
        elif kind in (
            QEvent.MouseButtonPress, QEvent.MouseButtonDblClick,
            QEvent.NonClientAreaMouseButtonPress, QEvent.NonClientAreaMouseButtonDblClick,
        ):
            event.accept()
            point = event.globalPos()
            if (kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick)
                    and event.button() == Qt.LeftButton
                    and not self._shell.frameGeometry().contains(point)):
                self._finish(point)
            else:
                self.cancel()
            return True
        elif kind == QEvent.Wheel:
            event.accept()
            return True
        return False


class ModalColourPick(ModalPickGrab):
    """Sample the live image on a successful grab; a miss or cancel is not an
    edit, and `missed`, when given, is told which it was in words."""

    def __init__(self, owner, picked, pick=None, missed=None) -> None:
        super().__init__(owner, self._sample)
        self._pick = pick
        self._picked = picked
        self._missed = missed

    def set_pick(self, pick) -> None:
        self.cancel()
        self._pick = pick

    @property
    def unavailable_reason(self) -> str:
        if self._pick is None:
            return "Picking needs the live image."
        if not picking_supported():
            return "Picking needs X11 (xcb)."
        return ""

    def start(self) -> bool:
        return self._pick is not None and super().start()

    def _sample(self, point) -> None:
        colour = None if point is None else self._pick(point)
        if colour is not None:
            self._picked(colour)
        elif self._missed is not None:
            self._missed(PICK_CANCELLED if point is None else PICK_MISSED)
