"""Atomic file replacement: temp file beside the target, fsync, then rename.

Extracted from the PNG save path so every format this program writes gets the
same guarantee rather than each one re-earning it. The property being defended
is not "the save succeeds": it is that a save which *fails* leaves the file
that was already there byte-for-byte untouched.

Three details are load-bearing and none of them is obvious from the outside:

- **The temp file goes in the destination directory**, never the system temp
  directory. `os.replace` is only atomic within one filesystem, and /tmp is
  routinely a different one, which would quietly degrade the swap into a copy
  that can be interrupted halfway.
- **`os.replace` is called through the module, not imported by name.** The
  failure tests monkeypatch `os.replace` to simulate the machine dying at the
  swap; a `from os import replace` here would bind the real function at import
  time and those tests would pass by never exercising anything.
- **`writing()` yields a file rather than taking bytes** so a large document
  streams into the temp file instead of being assembled in memory first. A
  five-layer 5000x5000 RGBA document is around 500 MB of raw pixels.

A caller wrapping the yielded file in something that buffers (a `ZipFile`,
say) **must finalise that wrapper before the context manager exits**. A zip
whose central directory has not been written yet is an unreadable archive, and
fsyncing one and then moving it over the user's file reaches the exact
corruption this module exists to prevent, just from the other direction.
Closing an inner `with` block ahead of the outer one is enough.

Saving must not change anything about the file except its bytes, which the
rename alone would:

- **The temp file is created with mode 0666 and left to the umask**, not
  through `tempfile`, which makes it 0600 and so would narrow every file this
  program saves to owner-only. The umask is never read with `os.umask`:
  reading it means setting it, and that is process-wide while worker threads
  may be creating files. A file that already exists keeps its own permission
  bits, copied across before the swap.
- **A symlink is saved through, not over.** The target is resolved first, so
  the link survives and the file it points at is the one replaced; renaming
  onto the link itself would silently turn it into a regular file.
- **The directory is fsynced after the rename** on POSIX, since the rename
  is a directory entry change and a power loss can otherwise undo it. A
  failure there is swallowed: the new bytes are already in place, and
  reporting the save as failed would be the one wrong answer.
- **On Windows a replace refused with `PermissionError` is retried** a few
  times with backoff, because antivirus scanners and the search indexer hold
  a freshly written file open for a moment.
"""

from __future__ import annotations

import os
import secrets
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from daubed import perf_trace

_REPLACE_RETRIES = 5 if os.name == "nt" else 0
_REPLACE_BACKOFF = 0.05

#: How many refused replaces have been retried in this process, for the
#: timing bench to report. Counting only: nothing reads it to decide anything.
replace_retries = 0


def _create_temp(target: Path) -> tuple[BinaryIO, Path]:
    """Create a fresh temp file beside `target`, permissions left to the umask."""

    def opener(name, flags):
        return os.open(name, flags | os.O_EXCL, 0o666)

    for _ in range(100):
        tmp_path = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
        try:
            return open(tmp_path, "wb", opener=opener), tmp_path
        except FileExistsError:
            continue
    raise FileExistsError(f"no free temporary name beside {target}")


def _replace(src: Path, dst: Path) -> None:
    global replace_retries
    for attempt in range(_REPLACE_RETRIES + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_RETRIES:
                raise
            replace_retries += 1
            perf_trace.count("retries")
            time.sleep(_REPLACE_BACKOFF * 2**attempt)


def _fsync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def writing(path: str | os.PathLike) -> Iterator[BinaryIO]:
    """Yield a binary file whose contents replace `path` on a clean exit.

    Anything raised inside the block propagates with the target untouched and
    the temp file removed.
    """
    path = Path(os.path.realpath(path))
    tmp_path = None
    try:
        tmp, tmp_path = _create_temp(path)
        with tmp:
            with perf_trace.inner_phase("write"):
                yield tmp
            with perf_trace.inner_phase("fsync"):
                tmp.flush()
                os.fsync(tmp.fileno())
        try:
            mode = stat.S_IMODE(os.stat(path).st_mode)
        except FileNotFoundError:
            pass
        else:
            os.chmod(tmp_path, mode)
        with perf_trace.inner_phase("replace"):
            _replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    with perf_trace.inner_phase("fsync"):
        _fsync_directory(path.parent)


def write_bytes(path: str | os.PathLike, data: bytes) -> None:
    """Replace `path` with `data`, atomically."""
    with writing(path) as fh:
        fh.write(data)
