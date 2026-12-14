"""Read a `.cube` colour lookup table into a `core/cube_lut.py` `CubeLut`.

A deliberate subset of the Iridas/Adobe and Resolve `.cube` formats, not a
claim that every `.cube` loads: one standalone 1D or 3D table, an optional
quoted `TITLE`, and an input domain given either as `DOMAIN_MIN`/`DOMAIN_MAX`
(three channels each) or as the matching Resolve `LUT_1D_INPUT_RANGE` /
`LUT_3D_INPUT_RANGE` scalar pair. Files holding a 1D shaper and a 3D cube
together are refused by name rather than half-read.

**Nothing is guessed.** No silent truncation or padding of rows, no
duplicate or unknown directives, no header after the first data row, and
no picking between two conflicting domain spellings. Each refusal says what
was wrong and, where it applies, on which line.

**Bounded by construction.** The byte and per-line limits are enforced on
the read itself, not only by a size check beforehand (a file can grow after
it is stat'ed, and a FIFO has no size). Headers and the declared size are
validated before the table is allocated, the table is filled row by row,
and no list of lines or rows is ever accumulated.

A file is data here, never a codec: it opens no image and is not on any
open or drop path.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass

import numpy as np

from daubed.core.cube_lut import CubeLut
from daubed.core.progress import NULL_PROGRESS, Progress


class CubeLutError(ValueError):
    """A file that is not a table this reader accepts. The message is a
    plain sentence for the user."""


class CubeLutLimitError(CubeLutError):
    """A well-formed file beyond one of this program's size limits, as
    opposed to a malformed one."""


@dataclass(frozen=True)
class CubeLimits:
    max_bytes: int = 32 * 1024 * 1024
    max_line: int = 4096
    max_1d: int = 65536
    max_3d: int = 65
    #: Largest magnitude accepted for a domain end or a table value.
    max_magnitude: float = 1e6


DEFAULT_LIMITS = CubeLimits()

_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_INTEGER = re.compile(r"[0-9]+\Z")
#: Fields split on spaces and tabs only, never on other Unicode whitespace.
_FIELDS = re.compile(r"[ \t]+")
_KEYWORD = re.compile(r"[A-Za-z_]")
_KNOWN = frozenset({
    "TITLE", "LUT_1D_SIZE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX",
    "LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE",
})
#: Report read progress about this often, in bytes.
_REPORT_EVERY = 256 * 1024


def _too_large(limits: CubeLimits) -> str:
    size = limits.max_bytes
    text = f"{size // (1024 * 1024)} MiB" if size % (1024 * 1024) == 0 else f"{size} bytes"
    return f"The file is larger than this program supports ({text})."


def _number(token: str, line_no: int, limits: CubeLimits) -> float:
    if not _NUMBER.match(token):
        raise CubeLutError(f"Line {line_no}: {token!r} is not a number.")
    value = float(token)
    if not np.isfinite(value) or abs(value) > limits.max_magnitude:
        raise CubeLutLimitError(
            f"Line {line_no}: {token} is outside the supported range "
            f"(magnitude up to {limits.max_magnitude:g})."
        )
    return value


def _strip_comment(text: str, line_no: int) -> str:
    """`text` with any `#` comment removed, leaving a quoted TITLE intact."""
    stripped = text.lstrip()
    if stripped.startswith("TITLE"):
        first = stripped.find('"')
        if first < 0 or stripped[len("TITLE"):first].strip(" \t"):
            raise CubeLutError(f'Line {line_no}: TITLE needs a quoted name, as in TITLE "Look".')
        second = stripped.find('"', first + 1)
        if second < 0:
            raise CubeLutError(f"Line {line_no}: the TITLE's quote is never closed.")
        rest = stripped[second + 1 :]
        cut = rest.find("#")
        return stripped[: second + 1] + (rest if cut < 0 else rest[:cut])
    cut = text.find("#")
    return text if cut < 0 else text[:cut]


class _Header:
    def __init__(self) -> None:
        self.title: str | None = None
        self.size_1d: int | None = None
        self.size_3d: int | None = None
        self.domain_min: tuple[float, ...] | None = None
        self.domain_max: tuple[float, ...] | None = None
        self.range_tag: str | None = None
        self.range: tuple[float, float] | None = None

    def take(self, keyword: str, text: str, args: list[str], line_no: int,
             limits: CubeLimits) -> None:
        if keyword not in _KNOWN:
            raise CubeLutError(f"Line {line_no}: unsupported keyword {keyword}.")
        if keyword == "TITLE":
            if self.title is not None:
                raise CubeLutError(f"Line {line_no}: TITLE appears twice.")
            first = text.find('"')
            second = text.find('"', first + 1)
            if text[second + 1 :].strip():
                raise CubeLutError(f"Line {line_no}: unexpected text after the TITLE.")
            self.title = text[first + 1 : second]
            return
        if keyword in ("LUT_1D_SIZE", "LUT_3D_SIZE"):
            attr = "size_1d" if keyword == "LUT_1D_SIZE" else "size_3d"
            if getattr(self, attr) is not None:
                raise CubeLutError(f"Line {line_no}: {keyword} appears twice.")
            if len(args) != 1 or not _INTEGER.match(args[0]):
                raise CubeLutError(f"Line {line_no}: {keyword} needs one whole number.")
            size = int(args[0])
            low, high = (2, limits.max_1d) if attr == "size_1d" else (2, limits.max_3d)
            if size < 2:
                raise CubeLutError(f"Line {line_no}: {keyword} must be at least 2.")
            if size > high:
                raise CubeLutLimitError(
                    f"Line {line_no}: {keyword} {size} is larger than this program "
                    f"supports ({low} to {high})."
                )
            setattr(self, attr, size)
            return
        if keyword in ("DOMAIN_MIN", "DOMAIN_MAX"):
            attr = "domain_min" if keyword == "DOMAIN_MIN" else "domain_max"
            if getattr(self, attr) is not None:
                raise CubeLutError(f"Line {line_no}: {keyword} appears twice.")
            if len(args) != 3:
                raise CubeLutError(
                    f"Line {line_no}: {keyword} needs three numbers (red, green, blue)."
                )
            setattr(self, attr, tuple(_number(a, line_no, limits) for a in args))
            return
        if self.range_tag is not None:
            raise CubeLutError(f"Line {line_no}: an input range is given twice.")
        if len(args) != 2:
            raise CubeLutError(f"Line {line_no}: {keyword} needs two numbers (minimum, maximum).")
        self.range_tag = keyword
        self.range = (_number(args[0], line_no, limits), _number(args[1], line_no, limits))

    def finish(self, line_no: int) -> tuple[int, int, tuple, tuple]:
        """`(dimension, size, domain_min, domain_max)` once data starts."""
        if self.size_1d is not None and self.size_3d is not None:
            raise CubeLutError(
                "This file holds a 1D shaper and a 3D table together, which is "
                "not supported. Export a single 1D or 3D table."
            )
        if self.size_1d is None and self.size_3d is None:
            raise CubeLutError(
                f"Line {line_no}: data starts before LUT_1D_SIZE or LUT_3D_SIZE."
            )
        dimension, size = (1, self.size_1d) if self.size_1d is not None else (3, self.size_3d)
        if self.range_tag is not None:
            if self.domain_min is not None or self.domain_max is not None:
                raise CubeLutError(
                    f"{self.range_tag} and DOMAIN_MIN/DOMAIN_MAX are both given; "
                    "use one way of stating the input range."
                )
            if self.range_tag != f"LUT_{dimension}D_INPUT_RANGE":
                raise CubeLutError(
                    f"{self.range_tag} does not match this file's {dimension}D table."
                )
            low = (self.range[0],) * 3
            high = (self.range[1],) * 3
        else:
            low = self.domain_min if self.domain_min is not None else (0.0, 0.0, 0.0)
            high = self.domain_max if self.domain_max is not None else (1.0, 1.0, 1.0)
        if not all(top > bottom for bottom, top in zip(low, high)):
            raise CubeLutError(
                "The input range must increase on every channel (minimum below maximum)."
            )
        return dimension, size, low, high


def read_cube_stream(
    stream, *, total: int = 0, limits: CubeLimits = DEFAULT_LIMITS,
    progress: Progress = NULL_PROGRESS,
) -> CubeLut:
    """Parse a binary `stream`. `total` is the expected byte count, used only
    for progress."""
    header = _Header()
    table: np.ndarray | None = None
    rows = 0
    expected = 0
    read = 0
    reported = 0
    line_no = 0
    dimension = size = 0
    low = high = None
    progress.report(0, max(total, 1), "Reading")
    while True:
        # Room for the line, CR and LF, so a CRLF line at the limit stays one line.
        raw = stream.readline(limits.max_line + 2)
        if not raw:
            break
        line_no += 1
        read += len(raw)
        if read > limits.max_bytes:
            raise CubeLutLimitError(_too_large(limits))
        body = raw.rstrip(b"\r\n")
        if len(body) > limits.max_line:
            raise CubeLutLimitError(
                f"Line {line_no} is longer than this program supports "
                f"({limits.max_line} characters)."
            )
        if line_no == 1 and body.startswith(b"\xef\xbb\xbf"):
            body = body[3:]
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            raise CubeLutError(f"Line {line_no} is not UTF-8 text.") from None
        if read - reported >= _REPORT_EVERY:
            reported = read
            progress.report(min(read, total) if total else 0, max(total, 1), "Reading")
        text = _strip_comment(text, line_no)
        tokens = [field for field in _FIELDS.split(text.strip(" \t")) if field]
        if not tokens:
            continue
        if _KEYWORD.match(tokens[0]):
            if table is not None:
                raise CubeLutError(
                    f"Line {line_no}: {tokens[0]} appears after the table data starts."
                )
            header.take(tokens[0], text, tokens[1:], line_no, limits)
            continue
        if table is None:
            dimension, size, low, high = header.finish(line_no)
            expected = size if dimension == 1 else size ** 3
            table = np.empty((expected, 3), dtype=np.float64)
        if len(tokens) != 3:
            raise CubeLutError(f"Line {line_no}: a table row needs three numbers.")
        if rows >= expected:
            raise CubeLutError(
                f"Line {line_no}: more table rows than the {expected} the size declares."
            )
        table[rows] = [_number(token, line_no, limits) for token in tokens]
        rows += 1
    if table is None:
        if header.size_1d is None and header.size_3d is None:
            raise CubeLutError("No LUT_1D_SIZE or LUT_3D_SIZE line: this is not a .cube table.")
        header.finish(line_no)
        raise CubeLutError("The file declares a table but holds no rows.")
    if rows != expected:
        raise CubeLutError(f"The table has {rows} rows; its size declares {expected}.")
    progress.report(max(total, 1), max(total, 1), "Reading")
    return CubeLut(dimension, size, low, high, table, header.title or "")


def read_cube(
    path, *, limits: CubeLimits = DEFAULT_LIMITS, progress: Progress = NULL_PROGRESS,
) -> CubeLut:
    """Read the `.cube` at `path`. Filesystem failures come back as
    `CubeLutError` too, with the system's reason, so a caller has one thing
    to catch. `Cancelled` from `progress` passes through."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise CubeLutError("This is not a regular file.")
        # Non-blocking, so a path swapped for a FIFO since the stat cannot hang the open.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise CubeLutError("This is not a regular file.")
            if info.st_size > limits.max_bytes:
                raise CubeLutLimitError(_too_large(limits))
            return read_cube_stream(stream, total=info.st_size, limits=limits, progress=progress)
    except OSError as error:
        raise CubeLutError(f"Could not read the file: {error.strerror or error}.") from None


__all__ = [
    "CubeLimits",
    "CubeLutError",
    "CubeLutLimitError",
    "DEFAULT_LIMITS",
    "read_cube",
    "read_cube_stream",
]
