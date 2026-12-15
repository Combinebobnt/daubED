"""The four-part file version a Windows executable's version resource holds,
from `daubed.__version__`.

Windows wants exactly four 16-bit integers, while daubED's version is a free
string (`0.1.0-dev`, `1.0`). The leading run of dot-separated integers is
taken and padded with zeros to four; anything after it (a `-dev` suffix) is
dropped, since the resource's string fields carry the full version anyway.
"""

from __future__ import annotations

import re


def file_version(version: str) -> tuple[int, int, int, int]:
    match = re.match(r"\d+(?:\.\d+)*", version)
    if match is None:
        raise ValueError(f"version {version!r} does not start with a number")
    parts = [int(p) for p in match.group(0).split(".")]
    if len(parts) > 4 or any(p > 0xFFFF for p in parts):
        raise ValueError(f"version {version!r} does not fit four 16-bit fields")
    return tuple(parts + [0] * (4 - len(parts)))  # type: ignore[return-value]
