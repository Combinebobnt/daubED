"""Collection-time probes for the outside programs some cross-check tests use.

Each probe asks for the codec, not the program: ImageMagick's AVIF and WebP
coders and ffmpeg's encoders are build options, so a program on PATH does not
promise them. A missing or failing program answers False, which leaves the
dependent tests undefined rather than skipped. `test_codec_probes.py` pins the
parsers, so a probe that silently stops matching cannot hide those tests.
"""

from __future__ import annotations

import re
import subprocess

# One `-list format` row: the name (IM6 marks a native coder with `*`), the
# module, then the three-letter mode such as `rw+`.
_FORMAT_ROW = re.compile(r"\s*(\S+?)\*?\s+\S+\s+([r-][w-][+-])\s")


def _probe(argv: list[str]) -> str:
    """`argv`'s stdout, or "" when the program is missing or fails."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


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
    return format_listing_has(_probe(["convert", "-list", "format"]), name, mode)


def ffmpeg_encodes(name: str) -> bool:
    return encoder_listing_has(_probe(["ffmpeg", "-hide_banner", "-encoders"]), name)
