"""In-memory session log: what the user has just done, for a bug report.

Never written to disk on its own. It exists to be snapshotted into a crash
dump and shown in Help > Session Log, so there is no log file to rotate, no
size on disk to care about, and nothing to configure.

**Two stores, not one ring.** `log_once` writes to a non-evicting header
holding the handful of once-per-session lifecycle lines (startup, version,
theme, the addon report), and `log` writes to a ring capped at
`MAX_RING_LINES`. A single ring loses that distinction the moment a real
editing session fills it, and it loses it most reliably in the long sessions
crashes come from: the startup and addon lines a report is built from are the
oldest, so they are the first evicted.

**Levels and coalescing.** `log` records at info, `warning` and `error` at
their own levels; the text form prefixes the latter two (`WARNING: `,
`ERROR: `) so the level survives a paste and a crash dump, and the dialog's
colour is never the only cue. A line identical to the ring's last one (same
level and text) bumps that entry's count instead of taking a slot, rendering
`message (xN)`, so a run of repeated edits cannot push everything else out of
the ring. `log_state(key, message)` replaces the ring's last line when that
line was logged under the same key, so cycling through six tools leaves one
line naming the tool actually used.

Qt-free and free of `daubed.core` alike. `core/` never logs: `HistoryStack.push`
takes a `HistoryItem` rather than a name, so logging there would mean reaching
into the item from the pure model layer for a UI-shaped string, and it fires
per push rather than per user gesture. The UI layer already holds a
user-facing name at each call site, so one gesture produces one line there.
Edits are found by diffing each document's history at the window's one
refresh point, in `edit_log.py`, which is Qt-free too.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime

MAX_RING_LINES = 1000

INFO = "info"
WARNING = "warning"
ERROR = "error"

_PREFIX = {INFO: "", WARNING: "WARNING: ", ERROR: "ERROR: "}


@dataclass
class _Entry:
    time: datetime
    level: str
    message: str
    count: int = 1
    key: str | None = None


_header: list[_Entry] = []
_ring: deque[_Entry] = deque(maxlen=MAX_RING_LINES)
# Check-last-then-bump is not atomic, and crashes log from threading.excepthook.
_lock = threading.Lock()


def _render(entry: _Entry) -> str:
    prefix = _PREFIX.get(entry.level, "")
    text = f"[{entry.time.strftime('%H:%M:%S')}] {prefix}{entry.message}"
    return f"{text} (x{entry.count})" if entry.count > 1 else text


def _append(level: str, message: str, key: str | None = None) -> None:
    now = datetime.now()
    with _lock:
        last = _ring[-1] if _ring else None
        if key is not None and last is not None and last.key == key:
            _ring[-1] = _Entry(now, level, message, key=key)
        elif (
            last is not None
            and last.key == key
            and last.level == level
            and last.message == message
        ):
            last.count += 1
            last.time = now
        else:
            _ring.append(_Entry(now, level, message, key=key))


def log(message: str) -> None:
    """Record a recurring event. Evicts the oldest line past the ring's cap."""
    _append(INFO, message)


def warning(message: str) -> None:
    """Record something the user should know went partly wrong."""
    _append(WARNING, message)


def error(message: str) -> None:
    """Record a failure: something the user asked for did not happen."""
    _append(ERROR, message)


def at_level(level: str, message: str) -> None:
    """`log`, `warning` or `error` chosen by a level computed elsewhere. An
    unknown level records at info rather than poisoning every later read."""
    _append(level if level in _PREFIX else INFO, message)


def log_state(key: str, message: str) -> None:
    """Record a state line that a following line under the same key replaces."""
    _append(INFO, message, key=key)


def log_once(message: str) -> None:
    """Record a once-per-session lifecycle line, which is never evicted."""
    with _lock:
        _header.append(_Entry(datetime.now(), INFO, message))


def entries() -> list[tuple[str, str]]:
    """(level, rendered line) pairs, header then ring, oldest first."""
    with _lock:
        return [(e.level, _render(e)) for e in (*_header, *_ring)]


def get_log_text() -> str:
    """The header lines, then the ring, oldest first."""
    return text_of(entries())


def text_of(pairs: list[tuple[str, str]]) -> str:
    """`get_log_text`'s form of an `entries()` snapshot."""
    return "\n".join(line for _, line in pairs) if pairs else "(empty)"


def clear() -> None:
    with _lock:
        _header.clear()
        _ring.clear()
