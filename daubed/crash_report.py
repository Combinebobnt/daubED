"""Crash dumps: building the report text, writing it, and the pending queue.

Qt-free, deliberately and load-bearingly. The hook this serves installs before
any PyQt5 import happens, because a broken PyQt5 install or a missing platform
plugin is a live first-launch failure and it is exactly the case a crash dump
has to survive. Anything here that needed Qt would produce nothing in the one
case it exists for. That is why `build_report` takes `env_text` as a parameter
rather than calling `ui/diagnostics.py`'s `diagnostics_text`: that module
imports `QT_VERSION_STR`, `PYQT_VERSION_STR` and two widget classes, and the
version string it needs lives on the main window.

`scrub_home` lives here rather than in `ui/diagnostics.py`, which now imports
it from here, for the same reason: the traceback is the section most likely to
carry a home path, and a scrub the caller has to remember is a scrub that will
be forgotten.

`dump_dir` is a parameter on every function, never a module constant, so a
test can point it at its own directory without monkeypatching a global.

Dump lifecycle: a fresh dump is `crash-<ts>-<hex>.txt`. Once it has been shown
to the user (the in-app dialog, or the next-launch sweep), `mark_reported`
renames it to the same name plus `.reported`, so it never nags twice but is
still there to attach to a bug report. `prune` only ever globs the un-reported
form, so `.reported` files accumulate without bound: accepted deliberately,
since keeping them is what they are for.
"""

from __future__ import annotations

import getpass
import os
import re
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from daubed import addons
from daubed.io import atomic

DUMP_PREFIX = "crash-"
DUMP_SUFFIX = ".txt"
REPORTED_SUFFIX = ".reported"
FAULTHANDLER_LOG_NAME = "faulthandler.log"

#: The infix a rotated faulthandler log carries in its name, and the only way
#: the sweep can tell one from an ordinary dump once it is on disk.
FAULTHANDLER_INFIX = "-faulthandler"

#: What a rotated faulthandler log gets for a summary line. A hard abort never
#: runs Python's own exception formatter, so such a file has no traceback
#: section at all, and `extract_summary` on it would show whatever line the
#: native dump happened to end on.
FAULTHANDLER_SUMMARY = "Hard crash (signal), see faulthandler log"

#: The session log's heading, a constant shared by the writer and the parser.
#: Never a literal in both: `extract_summary` finds where the traceback ends by
#: looking for it, so renaming it in one place only makes it silently return
#: the last line of the *log* instead of the exception line, and a test that
#: renames alongside it passes anyway. The traceback needs no heading of its
#: own: Python's "Traceback (most recent call last):" line already is one.
LOG_MARKER = "\nSession log:\n"

#: The perf trace's heading, after the session log, present only when the
#: trace was recording at the crash.
TRACE_MARKER = "\nPerf trace (newest entries):\n"

#: How many trace entries a dump carries: the minutes before the crash, not
#: the whole ring.
TRACE_ENTRIES = 200


#: What a path segment naming the user becomes once scrubbed.
USER_PLACEHOLDER = "<user>"

#: What may end a path segment, besides the end of the text: a separator, or a
#: character that closes a path in a traceback or a log line.
_SEGMENT_END = r"""(?=$|[/\\\s"'`:;,)\]>])"""


def _username() -> str:
    """The login name, or empty when the platform cannot say (a crash dump
    must still be written when this lookup itself fails)."""
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001, a failed lookup only narrows the scrub
        return ""


def scrub_home(text: str) -> str:
    """Replace the home directory with `~`, and any path segment equal to the
    username with `<user>`, wherever either appears.

    The second half is for paths outside home that still name the user, such
    as `/media/<user>/stick`, where Linux desktops mount removable drives. Only
    a whole segment counts, so a name that merely contains the username, or
    the username as a word in prose, is left alone.

    Both are read on every call rather than captured once at import, so this
    answers for the environment the program is actually running in. A home of
    `/` or an empty one is left alone: replacing either would rewrite
    unrelated text.
    """
    home = os.path.expanduser("~")
    if home and home != os.sep:
        text = text.replace(home.rstrip(os.sep), "~")
    user = _username()
    if not user:
        return text
    flags = re.IGNORECASE if os.name == "nt" else 0
    pattern = r"(?<=[/\\])" + re.escape(user) + _SEGMENT_END
    return re.sub(pattern, USER_PLACEHOLDER, text, flags=flags)


def crash_dir() -> Path:
    """Where dumps go, decided without Qt and without a new dependency.

    `$DAUBED_CRASH_DIR` wins when set. That is a supported override for a
    read-only or unwritable home, not only a test seam.

    Otherwise the platform's own config location, so dumps land beside the
    `.ini` the program already writes there, which is where someone looking
    for "daubED's files" is already looking. Not derived from `QSettings`:
    its native format on Windows is the registry, so that path's parent is
    not a directory at all, and reading it would need Qt to have started.
    """
    override = os.environ.get("DAUBED_CRASH_DIR")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "daubED" / "crashes"
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "daubED" / "crashes"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "daubED" / "crashes"


def build_report(
    exc_type: type[BaseException],
    exc_value: BaseException | None,
    exc_tb,
    *,
    env_text: str,
    log_text: str,
    trace_text: str = "",
) -> str:
    """The whole dump, as text: a timestamp, the environment block, the
    traceback, the session log, then the perf trace's newest entries when it
    was recording (`trace_text`, empty otherwise).

    The trace goes last, never before the session log: `extract_summary`
    reads the line before `LOG_MARKER` as the exception.

    Scrubbed once at the end rather than per section, so a home path cannot
    reach the file through whichever section nobody thought of.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if exc_value is not None:
        # `addons.detail`, not a third copy of the same three lines: the addon
        # loader already formats a failed unit's traceback exactly this way.
        tb_text = addons.detail(exc_value)
    else:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    report = (
        f"daubED crash report\n"
        f"Time: {timestamp}\n"
        f"\n{env_text}\n"
        f"\n{tb_text}\n"
        f"{LOG_MARKER}{log_text}\n"
    )
    if trace_text:
        report += f"{TRACE_MARKER}{trace_text}\n"
    return scrub_home(report)


def _dump_filename() -> str:
    # UTC, matching the header `build_report` stamps. A local-clock filename
    # beside a UTC header disagree by the timezone offset, which reads as a bug
    # the first time anyone compares them.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{DUMP_PREFIX}{timestamp}-{uuid.uuid4().hex[:8]}{DUMP_SUFFIX}"


def write_report(text: str, dump_dir: Path) -> Path:
    """Write `text` as a fresh dump and return where it landed.

    Through `io/atomic.py` for its `fsync`, not for its rename: a dump's name
    is fresh every time, so there is no existing file to protect, but a hard
    abort moments later could otherwise lose the dump to the page cache before
    it ever reached disk.
    """
    dump_dir.mkdir(parents=True, exist_ok=True)
    dest = dump_dir / _dump_filename()
    atomic.write_bytes(dest, text.encode("utf-8"))
    return dest


def prune(dump_dir: Path, keep: int = 5) -> None:
    """Delete the oldest dumps beyond `keep`, by mtime.

    By mtime rather than by name: a rotated faulthandler log is named for the
    time of the *previous* session's abort, so a name sort would retire it in
    the wrong order relative to the dumps written since.
    """
    if not dump_dir.is_dir():
        return
    dumps = sorted(
        dump_dir.glob(f"{DUMP_PREFIX}*{DUMP_SUFFIX}"),
        key=lambda path: path.stat().st_mtime,
    )
    for path in dumps[:-keep] if keep > 0 else dumps:
        path.unlink(missing_ok=True)


def pending_reports(dump_dir: Path) -> list[Path]:
    """Every dump not yet shown to the user, oldest first."""
    if not dump_dir.is_dir():
        return []
    return sorted(
        dump_dir.glob(f"{DUMP_PREFIX}*{DUMP_SUFFIX}"),
        key=lambda path: path.stat().st_mtime,
    )


def mark_reported(path: Path) -> Path | None:
    """Rename `path` so the sweep stops offering it. `None` if that failed.

    A failure degrades to showing the report again next launch rather than
    raising inside the sweep: on Windows `os.replace` raises `PermissionError`
    when another process holds the target open, and a dump the user has just
    opened in a text editor is exactly that case.
    """
    dest = path.with_name(path.name + REPORTED_SUFFIX)
    try:
        os.replace(path, dest)
    except OSError:
        return None
    return dest


def extract_summary(report_text: str) -> str:
    """The one-line `ExceptionType: message` summary out of a report.

    The last non-blank line before the session log, which is where the
    traceback ends. Used by the next-launch sweep, which has the dump file and
    not the exception object it came from. A file with no session log is not
    one of these reports, so it gets its own first line.
    """
    end = report_text.find(LOG_MARKER)
    if end == -1:
        lines = report_text.splitlines()
        return lines[0] if lines else ""
    lines = [line for line in report_text[:end].splitlines() if line.strip()]
    return lines[-1] if lines else ""


def summary_for(path: Path, report_text: str) -> str:
    """The summary line to show for a dump on disk.

    The one place that knows a rotated faulthandler log is not an ordinary
    report. Keyed on the same constant `rotate_faulthandler_log` names the file
    with, so the two cannot drift apart.
    """
    if FAULTHANDLER_INFIX in path.name:
        return FAULTHANDLER_SUMMARY
    return extract_summary(report_text)


def fingerprint(exc_type: type[BaseException], exc_tb) -> tuple:
    """`(exc_type, last frame's file and line)`: enough to recognise the same
    bug re-raising, without needing two tracebacks to be equal."""
    frames = traceback.extract_tb(exc_tb)
    location = (frames[-1].filename, frames[-1].lineno) if frames else (None, None)
    return (exc_type, location)


class RateLimiter:
    """One dump per fingerprint, up to a hard cap per process.

    Without it a raising `paintEvent` writes a dump and opens a dialog on every
    repaint, and this program repaints far more than a map viewer does.
    """

    def __init__(self, max_dumps: int = 3) -> None:
        self.max_dumps = max_dumps
        self.written = 0
        self._seen: set[tuple] = set()

    def should_write(self, fingerprint: tuple) -> bool:
        if fingerprint in self._seen or self.written >= self.max_dumps:
            return False
        self._seen.add(fingerprint)
        self.written += 1
        return True


def rotate_faulthandler_log(dump_dir: Path) -> Path | None:
    """Move a previous session's non-empty faulthandler log into the pending
    queue, and say where it went. `None` if there was nothing to move.

    Called before this session's `faulthandler.enable()`, which opens that same
    file for writing and so truncates it. The other order destroys a hard
    abort's only trace before the sweep can ever surface it.
    """
    log_path = dump_dir / FAULTHANDLER_LOG_NAME
    if not log_path.is_file() or log_path.stat().st_size == 0:
        return None
    dump_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(log_path.stat().st_mtime, timezone.utc)
    dest = dump_dir / (
        f"{DUMP_PREFIX}{stamp.strftime('%Y%m%d-%H%M%S')}"
        f"{FAULTHANDLER_INFIX}{DUMP_SUFFIX}"
    )
    os.replace(log_path, dest)
    return dest
