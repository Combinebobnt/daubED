"""Where an operation preview is built: off the GUI thread, one at a time.

A spatial preview can take seconds (Smart Fill reruns its whole fill per
value change), and building it inside `paint()` freezes the window for that
long. So the canvas hands the build to an executor here and keeps blitting
what it already has until the result comes back.

**One worker, one pending slot, latest request wins.** A drag produces a
request per value change, and only the newest is worth anything, so a new
request overwrites a pending one that has not started instead of queueing
behind it. The request that is already running is stopped through its
`CancelToken` by the canvas, which knows whether the new request made it
stale; this module only runs what it is given.

**Only numpy work happens on the worker.** The result goes back to the GUI
thread through a queued Qt signal, and the canvas builds its `ArgbBuffer`
there, because a buffer Qt paints from has to be Qt-allocated and Qt
allocation stays on the GUI thread.

**`cancel_and_join` waits without a timeout, on purpose.** It runs before an
operation's `apply` writes the layer the worker may be reading, and a join
that gave up after a deadline would let that write race the read. The wait is
short in practice: the long loops stop at the next tile or fill step once the
token is set.

Under pytest every canvas gets the synchronous executor (`tests/conftest.py`
installs it), so the existing paint-and-look tests see the preview in the
same paint that asked for it; the threaded one is tested explicitly.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from PyQt5.QtCore import QObject, Qt, pyqtSignal

from daubed import perf_trace
from daubed.core.progress import Cancelled, CancelToken, cancel_scope

#: `on_done(result, error)`: exactly one of the two is None.
DoneCallback = Callable[[Any, BaseException | None], None]

#: The key the perf trace's preview hooks get. One preview shows at a time, and
#: the session's line is named by whoever set the preview, not by this key.
PERF_KEY = "operation-preview"


def _run(build: Callable[[], Any], token: CancelToken):
    """`(result, error)` for one build, on whichever thread runs it. While
    recording, its time goes to the open preview session's `build`."""
    if not perf_trace.is_enabled():
        return _build(build, token)
    start = perf_trace.now()
    result, error = _build(build, token)
    perf_trace.preview_built(
        PERF_KEY, (perf_trace.now() - start) * 1000, isinstance(error, Cancelled)
    )
    return result, error


def _build(build: Callable[[], Any], token: CancelToken):
    try:
        with cancel_scope(token):
            token.check()
            return build(), None
    except Cancelled:
        # Cancellation is expected and its traceback can hold partially built image buffers.
        return None, Cancelled()
    except Exception as error:  # noqa: BLE001, handed to the GUI thread
        return None, error


class SynchronousPreviewExecutor:
    """Builds inside `submit` and calls `on_done` before returning."""

    def submit(self, build: Callable[[], Any], token: CancelToken, on_done: DoneCallback) -> None:
        result, error = _run(build, token)
        on_done(result, error)

    def cancel_and_join(self) -> None:
        return None

    @property
    def busy(self) -> bool:
        return False


class _Relay(QObject):
    """Carries a finished build's callback onto the GUI thread."""

    delivered = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        # Explicitly queued: the worker must never run GUI code, even when a
        # delivery races `submit` on the GUI thread itself.
        self.delivered.connect(self._call, Qt.QueuedConnection)

    @staticmethod
    def _call(callback) -> None:
        callback()


class ThreadedPreviewExecutor:
    """One daemon thread and one pending slot. Construct on the GUI thread."""

    def __init__(self) -> None:
        self._relay = _Relay()
        self._condition = threading.Condition()
        self._pending: tuple | None = None
        self._running = False
        self._thread: threading.Thread | None = None

    def submit(self, build: Callable[[], Any], token: CancelToken, on_done: DoneCallback) -> None:
        with self._condition:
            # Overwrites an unstarted request: latest wins.
            self._pending = (build, token, on_done)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._loop, name="daubed-preview", daemon=True
                )
                self._thread.start()
            self._condition.notify_all()

    @property
    def busy(self) -> bool:
        with self._condition:
            return self._running or self._pending is not None

    def cancel_and_join(self) -> None:
        """Drop the pending request and wait for the running one to return.

        The caller cancels the running request's token first; this only
        waits. Its result is still delivered, and the canvas drops it as stale.
        """
        with self._condition:
            self._pending = None
            while self._running:
                self._condition.wait()

    def _loop(self) -> None:
        while True:
            with self._condition:
                while self._pending is None:
                    self._condition.wait()
                build, token, on_done = self._pending
                self._pending = None
                self._running = True
            try:
                result = error = None
                result, error = _run(build, token)
                try:
                    # Bound now: the loop rebinds these names as soon as it
                    # takes the next request, before this delivery runs.
                    self._relay.delivered.emit(
                        lambda on_done=on_done, result=result, error=error: on_done(result, error)
                    )
                except RuntimeError:
                    # The relay's C++ side went with its canvas; nobody to tell.
                    pass
            finally:
                # The queued delivery owns these now. Don't pin stale buffers or tracebacks while
                # idle.
                del build, token, on_done, result, error
                with self._condition:
                    self._running = False
                    self._condition.notify_all()


def default_executor():
    """The executor a canvas gets unless one is injected."""
    return ThreadedPreviewExecutor()


__all__ = [
    "SynchronousPreviewExecutor",
    "ThreadedPreviewExecutor",
    "default_executor",
]
