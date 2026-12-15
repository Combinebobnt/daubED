"""Progress reporting and cooperative cancellation for a long computation.

The whole seam is one call: a long-running operation hands `report` how far it
has got, and `report` raises `Cancelled` if the user has asked it to stop.

**Raising rather than returning a flag is the load-bearing choice.** A
returned "keep going?" bool is one an implementation can forget to check, and
the user's symptom is a Cancel button that does nothing. An exception unwinds
the compute loop at whatever call depth it has reached, whether or not the
code in between knew cancellation existed.

**Who catches `Cancelled`: the caller that started the operation, never the
operation itself.** An operation builds its result into a working copy and
lets the exception propagate untouched; only a result that ran to completion
is assigned back into the document. "Every long operation must remember to
catch it" would be the same forget-hole the raise was chosen to close.

`RecordingProgress` and `CancelAfter` live here rather than in the tests so a
cancellation test is an ordinary synchronous call with no event loop at all:
this module is Qt-free, like the rest of `core/`, and a headless-import test
enforces it.

**A second way in, for work nobody handed a `Progress`.** A preview rendered
on a background thread calls the operation's own code, which reports to a
no-op `Progress` because nobody is watching a progress bar. That work still
has to stop the moment its result is stale. `cancel_scope` installs a
`CancelToken` in a `ContextVar` for the duration of a call, and the long
loops (`ops/kernel.py`'s `tiled`, `core/inpaint.py`'s fill) call
`check_cancelled`, which raises the same `Cancelled`. The operation's own
code never learns the token exists. A `ContextVar` rather than a global,
because the scope belongs to the thread doing the work: the GUI thread
applying an operation for real must never see a preview worker's token.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Protocol, runtime_checkable


class Cancelled(Exception):
    """The user asked a long-running operation to stop."""


class CancelToken:
    """A flag one thread sets and another polls. Setting it is permanent."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        """Raise `Cancelled` if this token has been set."""
        if self._event.is_set():
            raise Cancelled


_CURRENT_TOKEN: ContextVar[CancelToken | None] = ContextVar(
    "daubed_cancel_token", default=None
)


def current_cancel_token() -> CancelToken | None:
    """The token `cancel_scope` installed in this context, or None.

    **Read it once on the calling thread and hand the object on** when the
    work fans out to a thread pool: a `ContextVar` does not follow a task
    into a pool worker, so a lookup made there always answers None.
    """
    return _CURRENT_TOKEN.get()


def check_cancelled() -> None:
    """Raise `Cancelled` if the current context's token has been set."""
    token = _CURRENT_TOKEN.get()
    if token is not None:
        token.check()


@contextmanager
def cancel_scope(token: CancelToken) -> Iterator[CancelToken]:
    """Make `token` the one `check_cancelled` consults, for this block only."""
    reset = _CURRENT_TOKEN.set(token)
    try:
        yield token
    finally:
        _CURRENT_TOKEN.reset(reset)


@runtime_checkable
class Progress(Protocol):
    """Where a long-running operation reports how far it has got."""

    def report(self, done: int, total: int, note: str = "") -> None:
        """Record that `done` of `total` steps are finished.

        Raises `Cancelled` if the user has asked to stop. `note` is an
        optional short description of the current step.
        """
        ...


class _NullProgress:
    """Accepts every report and never cancels."""

    def report(self, done: int, total: int, note: str = "") -> None:
        return None

    def __repr__(self) -> str:
        return "NULL_PROGRESS"


#: A no-op `Progress`, for running a long operation with nobody watching.
NULL_PROGRESS: Progress = _NullProgress()


class RecordingProgress:
    """Captures every report as a `(done, total, note)` tuple, never cancels."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str]] = []

    def report(self, done: int, total: int, note: str = "") -> None:
        self.calls.append((done, total, note))


class CancelAfter(RecordingProgress):
    """Raises `Cancelled` on the `n`th report (1-based) and on every one after.

    Records each report first, including the one that raises, so a test can
    also see how far the operation got before it stopped.
    """

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        super().__init__()
        self.n = n

    def report(self, done: int, total: int, note: str = "") -> None:
        super().report(done, total, note)
        if len(self.calls) >= self.n:
            raise Cancelled


class ProgressSpan:
    """One member's share of a run over `count` members, as a `Progress`.

    A report of `done` of `total` from inside member `index` (0-based) is
    forwarded as `index * total + done` of `count * total`, so the whole run
    fills one bar from start to end, with "Layer 2 of 3" in front of the note.
    A `Cancelled` from `progress` passes straight through.
    """

    def __init__(self, progress: Progress, index: int, count: int) -> None:
        if count < 1 or not 0 <= index < count:
            raise ValueError(f"member {index} is outside 0..{count - 1}")
        self.progress = progress
        self.index = index
        self.count = count

    def report(self, done: int, total: int, note: str = "") -> None:
        label = f"Layer {self.index + 1} of {self.count}"
        self.progress.report(
            self.index * total + done,
            self.count * total,
            f"{label}: {note}" if note else label,
        )


class TimeLeft:
    """Forwards every report to `progress`, adding a time-left estimate to its note.

    For an operation slow enough that a bar crawling through one percent looks
    stuck. The estimate is the time so far scaled by the work left, so it says
    nothing until `DELAY` seconds have passed and one percent is done, when the
    rate has settled enough to be worth reading. `clock` is injectable for tests.
    A `Cancelled` from `progress` passes straight through.
    """

    DELAY = 5.0

    def __init__(self, progress: Progress, clock: Callable[[], float] = time.monotonic) -> None:
        self.progress = progress
        self.clock = clock
        self.start = clock()

    def left(self, done: int, total: int) -> str:
        """The note for `done` of `total`, or "" while it is too early to say."""
        elapsed = self.clock() - self.start
        if elapsed < self.DELAY or total <= 0 or done * 100 < total:
            return ""
        seconds = elapsed * (total - done) / done
        if seconds < 60:
            return "Less than a minute left"
        return f"About {int(seconds / 60 + 0.5)} min left"

    def report(self, done: int, total: int, note: str = "") -> None:
        left = self.left(done, total)
        if left:
            note = f"{note}, {left.lower()}" if note else left
        self.progress.report(done, total, note)


__all__ = [
    "NULL_PROGRESS",
    "CancelAfter",
    "CancelToken",
    "Cancelled",
    "Progress",
    "ProgressSpan",
    "RecordingProgress",
    "TimeLeft",
    "cancel_scope",
    "check_cancelled",
    "current_cancel_token",
]
