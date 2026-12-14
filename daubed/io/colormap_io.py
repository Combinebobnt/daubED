"""Reading Doom-family colormaps: the light tables a software renderer maps
each palette index through at a given light level.

A table is `rows` rows of 256 indices, one row per light level, row 0 the
brightest. Doom's own COLORMAP is 34 rows (32 light levels, the
invulnerability inverse, one unused row), Hexen's FOGMAP has the same
layout, and Boom's `C_START`/`C_END` maps are more of the same. **Any
positive multiple of 256 bytes is accepted**, since a port or a mod may ship
a table with a different number of rows; only the row labels assume Doom's
layout, and only when a table has exactly 34 rows.

Sources, all read-only (this module never writes, and never opens a file
for writing):

- a WAD: `COLORMAP`, `FOGMAP` and every lump between `C_START` and `C_END`;
- a pk3 (a zip): root `colormap.*`/`fogmap.*` and every file under
  `colormaps/`, matched case-insensitively;
- a raw lump (`.lmp`, `.cmp`, `.colormap`): one table.

A WAD or pk3 carrying its own PLAYPAL also yields block 0 of it, so the
caller can warn when the tables were built for a different palette from the
document's: a row is applied to the document's indices directly, and on a
foreign palette those indices mean other colours.

Never imports PyQt5 (the headless-import test covers all of `io/`).
"""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from daubed.core.palette import Palette
from daubed.io import wad_dir
from daubed.io.palette_io import base_playpal

#: Indices per colormap row.
ROW_SIZE = 256

#: Rows in Doom's own COLORMAP, the one layout the row labels describe.
DOOM_ROWS = 34

WAD_EXTENSIONS = (".wad", ".iwad", ".pwad")
PK3_EXTENSIONS = (".pk3", ".ipk3", ".zip")
RAW_EXTENSIONS = (".lmp", ".cmp", ".colormap")


class ColormapReadError(Exception):
    """A file could not be read as a colormap source."""


@dataclass(frozen=True, eq=False)
class ColormapTable:
    """One light table: `rows` is `uint8[n, 256]`, read-only."""

    name: str
    rows: np.ndarray

    @property
    def row_labels(self) -> tuple[str, ...]:
        return row_labels(len(self.rows))


@dataclass(frozen=True, eq=False)
class ColormapSet:
    """Every table read from one file, with the file's own base palette."""

    tables: tuple[ColormapTable, ...]
    source: str
    labels: tuple[str, ...]
    #: Block 0 of the source's PLAYPAL, or None when it carries none.
    playpal: Palette | None = None


def row_labels(rows: int) -> tuple[str, ...]:
    """Doom's meanings for a 34-row table, plain numbers otherwise."""
    if rows != DOOM_ROWS:
        return tuple(str(i) for i in range(rows))
    named = {
        0: "0 - full bright",
        31: "31 - darkest",
        32: "32 - invulnerability",
        33: "33 - unused",
    }
    return tuple(named.get(i, str(i)) for i in range(rows))


def table_from_bytes(data: bytes, name: str) -> ColormapTable:
    """One table from a lump's bytes. Raises when the length is not a
    positive multiple of 256, since a partial row has no meaning."""
    if len(data) == 0 or len(data) % ROW_SIZE != 0:
        raise ColormapReadError(
            f"{name}: {len(data)} bytes is not a colormap. A colormap is one "
            f"or more rows of {ROW_SIZE} bytes, one row per light level."
        )
    rows = np.frombuffer(data, dtype=np.uint8).reshape(-1, ROW_SIZE).copy()
    rows.flags.writeable = False
    return ColormapTable(name=name, rows=rows)


def read_colormaps(path: str | os.PathLike) -> ColormapSet:
    """Every colormap in `path`, dispatched on its extension. Never writes."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in WAD_EXTENSIONS:
        return _read_wad(path.read_bytes(), path.name)
    if ext in PK3_EXTENSIONS:
        return _read_pk3(path)
    if ext in RAW_EXTENSIONS:
        table = table_from_bytes(path.read_bytes(), path.name)
        return ColormapSet(tables=(table,), source=path.name, labels=(table.name,))
    raise ColormapReadError(f"{path.name}: not a WAD, pk3 or raw colormap lump")


def file_filter() -> str:
    """The Load dialog's filter string."""
    def globs(extensions):
        return " ".join(f"*{ext}" for ext in extensions)

    every = WAD_EXTENSIONS + PK3_EXTENSIONS + RAW_EXTENSIONS
    return ";;".join(
        (
            f"Colormap sources ({globs(every)})",
            f"WAD files ({globs(WAD_EXTENSIONS)})",
            f"pk3 archives ({globs(PK3_EXTENSIONS)})",
            f"Raw colormap lumps ({globs(RAW_EXTENSIONS)})",
            "All files (*)",
        )
    )


def _collected(found, source: str, playpal: Palette | None) -> ColormapSet:
    if not found:
        raise ColormapReadError(
            f"{source}: no colormap found (looked for COLORMAP, FOGMAP and "
            "maps between C_START and C_END)"
        )
    tables = tuple(table_from_bytes(data, name) for name, data in found)
    return ColormapSet(
        tables=tables,
        source=source,
        labels=tuple(table.name for table in tables),
        playpal=playpal,
    )


def _read_wad(data: bytes, source: str) -> ColormapSet:
    try:
        found = []
        for name in ("COLORMAP", "FOGMAP"):
            body = wad_dir.lump(data, name)
            if body is not None:
                found.append((name, body))
        found.extend(wad_dir.between(data, "C_START", "C_END"))
        playpal = wad_dir.lump(data, "PLAYPAL")
    except wad_dir.WadFormatError as error:
        raise ColormapReadError(f"{source}: {error}") from None
    return _collected(found, source, None if playpal is None else base_playpal(playpal))


def _read_pk3(path: Path) -> ColormapSet:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            found = []
            playpal = None
            for info in archive.infolist():
                if info.is_dir():
                    continue
                member = PurePosixPath(info.filename)
                parts = [part.lower() for part in member.parts]
                stem = member.stem.lower()
                if len(parts) == 1 and stem in ("colormap", "fogmap"):
                    found.append((info.filename, archive.read(info)))
                elif len(parts) > 1 and parts[0] == "colormaps":
                    found.append((info.filename, archive.read(info)))
                elif len(parts) == 1 and stem == "playpal" and playpal is None:
                    playpal = base_playpal(archive.read(info))
    except (zipfile.BadZipFile, OSError) as error:
        raise ColormapReadError(f"{path.name}: not a readable pk3 ({error})") from None
    return _collected(found, path.name, playpal)
