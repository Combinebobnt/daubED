"""Collection-time probes for the outside programs some cross-check tests use.

Each probe asks for the codec, not the program: ImageMagick's AVIF and WebP
coders and ffmpeg's encoders are build options, so a program on PATH does not
promise them. A missing or failing program answers False, which leaves the
dependent tests undefined rather than skipped. `test_codec_probes.py` pins the
parsers, so a probe that silently stops matching cannot hide those tests.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath

# One `-list format` row: the name (IM6 marks a native coder with `*`), the
# module, then the three-letter mode such as `rw+`.
_FORMAT_ROW = re.compile(r"\s*(\S+?)\*?\s+\S+\s+([r-][w-][+-])\s")


def _probe(argv: list[str]) -> str:
    """`argv`'s stdout, or "" when the program is missing or fails."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def is_under_windows_root(path: str, system_root: str | None) -> bool:
    """Whether `path` lies under `system_root`, judged as Windows paths (so
    case-blind). An unknown root counts as covering everything."""
    if not system_root:
        return True
    return PureWindowsPath(path).is_relative_to(PureWindowsPath(system_root))


def is_windows_own_program(found: str) -> bool:
    """Whether `found` (a `shutil.which` answer) is one Windows itself ships."""
    if sys.platform != "win32":
        return False
    root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    return is_under_windows_root(str(Path(found).resolve()), root)


@functools.cache
def imagemagick_convert() -> str | None:
    """The absolute path of ImageMagick's `convert`, or None.

    Callers run this path, never a bare "convert": Windows has a `convert.exe`
    of its own under its system directory that converts disk volumes, and
    process creation there searches the system directory before `PATH`. So on
    Windows a `convert` resolving under `SystemRoot` is refused without ever
    being run, and anywhere else `convert -version` must name ImageMagick.
    """
    found = shutil.which("convert")
    if found is None or is_windows_own_program(found):
        return None
    found = str(Path(found).absolute())
    return found if "ImageMagick" in _probe([found, "-version"]) else None


def format_listing_has(listing: str, name: str, mode: str) -> bool:
    """Whether a `-list format` listing names `name` with every letter of `mode`."""
    for line in listing.splitlines():
        found = _FORMAT_ROW.match(line)
        if found and found.group(1) == name:
            return all(letter in found.group(2) for letter in mode)
    return False


def encoder_listing_has(listing: str, name: str) -> bool:
    """Whether an `ffmpeg -encoders` listing has an encoder called `name`."""
    return any(line.split()[1:2] == [name] for line in listing.splitlines())


def imagemagick_lists(name: str, mode: str) -> bool:
    convert = imagemagick_convert()
    if convert is None:
        return False
    return format_listing_has(_probe([convert, "-list", "format"]), name, mode)


def ffmpeg_encodes(name: str) -> bool:
    return encoder_listing_has(_probe(["ffmpeg", "-hide_banner", "-encoders"]), name)
