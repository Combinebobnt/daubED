"""The hard-case set, shared by the tests that run real-shaped files end to end.

`tools/make_corpus.py`'s `hard_cases()` builds about a dozen sprite-like PNGs
covering the awkward cases real sprite sets hold: two transparent indices,
partial-alpha palette ramps, a corrupt-CRC `grAb` with negative offsets, a
4-bit file with a 15-entry palette, a short palette, truecolour, no transparent
index, a transparent entry whose RGB duplicates an opaque one, duplicate opaque
colours, and one file large enough to take the compositor's banded path.

Names are available at collection time for parametrize ids (generating the set
takes a fraction of a second). Files reach disk on first use, once per
process, in a temporary directory that is cleaned up when the process exits,
for the tests that need a real path (the command-line open, `png_doc.load`).
"""

from __future__ import annotations

import functools
import tempfile
from pathlib import Path

from tools.make_corpus import CorpusFile, hard_cases

#: The fewest files the set may hold. Every consumer guards on this, since a
#: parametrize over an empty list is a silently passing test.
MIN_FILES = 10
MIN_INDEXED = 8


def files() -> tuple[CorpusFile, ...]:
    return hard_cases()


def names() -> list[str]:
    """Every hard case's file stem, in generator order."""
    return [Path(f.name).stem for f in files()]


def indexed_names() -> list[str]:
    """The stems of the indexed (colour type 3) hard cases, read from tags."""
    return [
        Path(f.name).stem
        for f in files()
        if any(tag.startswith("ct3-") for tag in f.tags)
    ]


#: Held for the life of the process; its finalizer removes the directory.
_TEMP: tempfile.TemporaryDirectory | None = None


@functools.cache
def directory() -> Path:
    """The hard cases written as PNGs under one temporary directory."""
    global _TEMP
    _TEMP = tempfile.TemporaryDirectory(prefix="daubed-hard-cases-")
    root = Path(_TEMP.name)
    for f in files():
        (root / Path(f.name).name).write_bytes(f.data)
    return root


def path(name: str) -> Path:
    """The on-disk path of the hard case whose stem is `name`."""
    return directory() / f"{name}.png"


def paths() -> list[Path]:
    """Every hard case on disk, in generator order."""
    return [path(name) for name in names()]
