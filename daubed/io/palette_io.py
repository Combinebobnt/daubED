"""Palette interchange: reading a palette out of a file (PLAYPAL/WAD, raw
`.pal`/`.lmp`, JASC `.pal` text, GIMP `.gpl`, Adobe `.act`, another PNG's own
PLTE/tRNS, Paint.NET's plain-text `.txt`, or a Build Engine `PALETTE.DAT`),
and writing one back out as a
standalone palette file. Reading never writes to the file it reads. Never
imports PyQt5: the headless-import test enforces that for all of `io/`, and
this module has no dialog of its own to justify an exception.

**Writing is atomic** through `io/atomic.py`, like every image save, and it
never touches a document: exporting a palette is not an edit, so it records
no history. A format that cannot hold what the palette carries (alpha, more
than one transparent entry, fewer than 256 entries for a fixed-size raw
block) says so through `save_losses`, answered from the palette alone.

**`.pal` means two different formats.** A raw 768-byte PLAYPAL-style block
and JASC-PAL text share the extension. Reading tells them apart by content:
JASC text starts with the literal `JASC-PAL`. Writing cannot sniff, so the
save table offers both under `.pal` and the chosen dialog filter decides,
with a plain `.pal` meaning raw, as Doom tools expect.

**The WAD directory is read by `io/wad_dir.py`**, shared with the colormap
reader. Its module note says why it was written from the format description
rather than ported.

**`.lmp` here means a raw palette, and that deliberately does not collide with
the same extension meaning a Doom picture lump.** `PALETTE_FORMATS` below is a
second dispatch table, separate from `io/formats.py`'s, and it is reached only
from a palette-loading dialog, never from File > Open. So a future picture
codec claiming `.lmp` in `CODECS` takes nothing away from this one: the two
tables answer different questions and neither consults the other. This module
must not import `io/formats.py`, which is what keeps that true rather than
merely intended.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from daubed.core.palette import LUT_SIZE, Palette
from daubed.io import atomic, wad_dir
from daubed.io.png_chunks import PngError, read_chunks

#: Bytes per PLAYPAL block: 256 entries, 3 bytes (RGB) each.
BLOCK_SIZE = 768


class PaletteReadError(Exception):
    """A file could not be read as a palette source."""


@dataclass(frozen=True)
class PaletteSet:
    """One or more palettes read from a single file."""

    palettes: tuple[Palette, ...]
    source: str  # e.g. "PLAYPAL" - the lump or file the blocks came from
    block_labels: tuple[str, ...]  # "0 - base", "3 - pain", ... for the picker


def _blocks_from_playpal(data: bytes, source: str) -> PaletteSet:
    if len(data) == 0 or len(data) % BLOCK_SIZE != 0:
        raise PaletteReadError(
            f"{source}: {len(data)} bytes is not a positive multiple of "
            f"{BLOCK_SIZE} (768 bytes per 256-colour block)"
        )
    count = len(data) // BLOCK_SIZE
    palettes = tuple(
        Palette.from_rgb_bytes(data[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE])
        for i in range(count)
    )
    labels = tuple(_BLOCK_NAMES.get(i, str(i)) for i in range(count))
    return PaletteSet(palettes=palettes, source=source, block_labels=labels)


#: Doom's own PLAYPAL block meanings (doomdef.h's STARTREDPALS/STARTBONUSPALS/
#: RADIATIONPAL), for the picker. A block outside this range falls back to a
#: bare index (`_blocks_from_playpal` above).
_BLOCK_NAMES = {
    0: "0 - base",
    **{i: f"{i} - red pain tint" for i in range(1, 9)},
    **{i: f"{i} - bonus pickup tint" for i in range(9, 13)},
    13: "13 - radiation suit tint",
}


def _read_wad(data: bytes, path: str) -> PaletteSet:
    try:
        playpal = wad_dir.lump(data, "PLAYPAL")
    except wad_dir.WadFormatError as error:
        raise PaletteReadError(f"{path}: {error}") from None
    if playpal is None:
        raise PaletteReadError(f"{path}: no PLAYPAL lump found")
    return _blocks_from_playpal(playpal, "PLAYPAL")


def base_playpal(data: bytes) -> Palette | None:
    """Block 0 of a PLAYPAL lump's bytes, or None when they are not one.
    For a caller that wants the palette only as a cross-check."""
    try:
        return _blocks_from_playpal(data, "PLAYPAL").palettes[0]
    except PaletteReadError:
        return None


def _read_png(data: bytes, path: str) -> PaletteSet:
    """A damaged container or a malformed `PLTE`/`tRNS` refuses as a
    `PaletteReadError`, like every other reader here, rather than escaping as
    the chunk reader's or `Palette`'s own error type."""
    try:
        chunks = {chunk.type: chunk.data for chunk in read_chunks(data)}
    except PngError as exc:
        raise PaletteReadError(f"{path}: {exc}") from None
    plte = chunks.get("PLTE")
    if plte is None:
        raise PaletteReadError(f"{path}: PNG has no PLTE chunk (not an indexed image)")
    trns = chunks.get("tRNS")
    try:
        palette = Palette.from_rgb_bytes(plte, trns)
    except ValueError as exc:
        raise PaletteReadError(f"{path}: unusable PLTE or tRNS chunk: {exc}") from None
    return PaletteSet(palettes=(palette,), source=Path(path).name, block_labels=("0",))


#: One line per colour: `aarrggbb`, case-insensitive hex.
_PAINTNET_LINE_RE = re.compile(r"^[0-9A-Fa-f]{8}$")

#: What a short Paint.NET file is padded with, matching this project's own
#: opaque-white default (`ui/colours_panel.py`'s `DEFAULT_SECONDARY`).
_PAINTNET_PAD_ENTRY = (255, 255, 255, 255)


def _read_paintnet_txt(data: bytes, path: str, *, pad: bool = True) -> PaletteSet:
    """Paint.NET's plain-text palette interchange: one `aarrggbb` hex value
    per line (alpha, red, green, blue), `;` starts a comment line, blank
    lines are skipped. Paint.NET's own palettes hold 96 entries.

    `core/palette.py`'s `Palette` itself is *not* fixed at 256 (it holds
    1..`LUT_SIZE` entries, and `_read_png`/`_blocks_from_playpal` above both
    preserve the source's own length rather than padding it). This reader
    normalises to exactly `LUT_SIZE` anyway, because Paint.NET's own palette
    is a fixed-size app-level strip rather than an image's own colour table:
    there is no "source length" to preserve faithfully, only a shorter or
    longer text file than the 256 slots the import targets. A short file is
    padded with opaque white; truncation stops reading outright once 256
    colours are in hand, so a malformed line past that point is dropped along
    with everything else past it rather than refusing the file. A malformed
    line at or before entry 256 still refuses, matching every other reader in
    this module, as does a file with no colour lines at all: an empty result
    would silently become 256 unrelated white entries instead.

    **`pad=False` keeps the file's own length instead**, for a caller that
    wants the colours a file lists rather than a 256-slot palette (the
    favourites strip, where a padding white would be a colour nobody chose).
    The whole file is then parsed: more than `LUT_SIZE` colours, or a
    malformed line anywhere, refuses rather than being truncated away.

    A leading UTF-8 byte-order mark is dropped: Paint.NET writes one.
    """
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PaletteReadError(f"{path}: not valid UTF-8 text: {exc}") from None

    colours: list[tuple[int, int, int, int]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if pad and len(colours) >= LUT_SIZE:
            break
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if not _PAINTNET_LINE_RE.match(line):
            raise PaletteReadError(
                f"{path}: line {lineno}: not an 8-digit aarrggbb hex colour: "
                f"{raw_line!r}"
            )
        alpha, red, green, blue = (
            int(line[i : i + 2], 16) for i in range(0, 8, 2)
        )
        colours.append((red, green, blue, alpha))
        if not pad and len(colours) > LUT_SIZE:
            # Stops at the first colour too many, so a huge file costs nothing.
            raise PaletteReadError(
                f"{path}: line {lineno}: more than the {LUT_SIZE} colours a palette holds"
            )

    if not colours:
        raise PaletteReadError(f"{path}: no colour lines found")

    if pad:
        colours += [_PAINTNET_PAD_ENTRY] * (LUT_SIZE - len(colours))

    entries = np.array(colours, dtype=np.uint8)
    non_opaque = np.flatnonzero(entries[:, 3] != 255)
    trns_length = int(non_opaque[-1]) + 1 if non_opaque.size else None

    palette = Palette(entries=entries, trns_length=trns_length)
    return PaletteSet(palettes=(palette,), source=Path(path).name, block_labels=("0",))


def _decode_text(data: bytes, path: str) -> list[str]:
    """`data` as UTF-8 lines (a leading byte-order mark dropped), or a refusal."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PaletteReadError(f"{path}: not valid UTF-8 text: {exc}") from None
    return text.splitlines()


#: A plain decimal integer; stricter than `int()`, which also takes `1_0`.
_DECIMAL_RE = re.compile(r"^-?[0-9]+$")


def _parse_channels(tokens: list[str], path: str, lineno: int) -> tuple[int, int, int]:
    """Three decimal 0..255 channel values, or a refusal naming the line."""
    if not all(_DECIMAL_RE.match(token) for token in tokens):
        raise PaletteReadError(
            f"{path}: line {lineno}: expected three whole numbers for red, green "
            f"and blue, found {' '.join(tokens)!r}"
        )
    values = tuple(int(token) for token in tokens)
    for value in values:
        if not 0 <= value <= 255:
            raise PaletteReadError(
                f"{path}: line {lineno}: colour value {value} is outside 0 to 255"
            )
    return values  # type: ignore[return-value]


def _opaque_set(colours: list[tuple[int, int, int]], path: str) -> PaletteSet:
    """One opaque palette at the file's own length, refusing zero or too many."""
    if not colours:
        raise PaletteReadError(f"{path}: the file lists no colours")
    if len(colours) > LUT_SIZE:
        raise PaletteReadError(
            f"{path}: the file lists {len(colours)} colours, more than the "
            f"{LUT_SIZE} a palette can hold"
        )
    rgb = bytes(channel for colour in colours for channel in colour)
    palette = Palette.from_rgb_bytes(rgb)
    return PaletteSet(palettes=(palette,), source=Path(path).name, block_labels=("0",))


#: The magic first line of a GIMP palette.
GPL_MAGIC = "GIMP Palette"


def _read_gpl(data: bytes, path: str) -> PaletteSet:
    """GIMP's `.gpl`: the magic line, optional `Name:`/`Columns:` headers,
    `#` comments, then one `R G B [name]` line per colour. Keeps the file's
    own length; GIMP palettes carry no alpha, so every entry is opaque."""
    lines = _decode_text(data, path)
    if not lines or lines[0].strip() != GPL_MAGIC:
        raise PaletteReadError(
            f"{path}: not a GIMP palette (the first line is not \"{GPL_MAGIC}\")"
        )
    colours: list[tuple[int, int, int]] = []
    for lineno, raw_line in enumerate(lines[1:], start=2):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("Name:", "Columns:")):
            continue
        tokens = line.split(None, 3)
        if len(tokens) < 3:
            raise PaletteReadError(
                f"{path}: line {lineno}: expected red, green and blue values, "
                f"found {raw_line.strip()!r}"
            )
        colours.append(_parse_channels(tokens[:3], path, lineno))
    return _opaque_set(colours, path)


#: The first line of a JASC (Paint Shop Pro) palette, and its only version.
JASC_MAGIC = "JASC-PAL"
JASC_VERSION = "0100"


def _is_jasc(data: bytes) -> bool:
    """Whether a `.pal` is JASC text rather than a raw RGB block."""
    return data.removeprefix(b"\xef\xbb\xbf").startswith(JASC_MAGIC.encode("ascii"))


def _read_jasc(data: bytes, path: str) -> PaletteSet:
    """JASC `.pal` text: `JASC-PAL`, `0100`, a colour count, then exactly
    that many `R G B` lines. Blank lines are skipped; anything else past the
    counted colours refuses, since a count that disagrees with the file is
    the file saying two different things."""
    lines = [
        (lineno, line.strip())
        for lineno, line in enumerate(_decode_text(data, path), start=1)
        if line.strip()
    ]
    if not lines or lines[0][1] != JASC_MAGIC:
        raise PaletteReadError(
            f"{path}: not a JASC palette (the first line is not \"{JASC_MAGIC}\")"
        )
    if len(lines) < 3:
        raise PaletteReadError(f"{path}: JASC palette header is incomplete")
    if lines[1][1] != JASC_VERSION:
        raise PaletteReadError(
            f"{path}: JASC palette version {lines[1][1]!r} is not the "
            f"supported {JASC_VERSION}"
        )
    count_line, count_text = lines[2]
    if not _DECIMAL_RE.match(count_text) or count_text.startswith("-"):
        raise PaletteReadError(
            f"{path}: line {count_line}: expected the colour count, found "
            f"{count_text!r}"
        )
    count = int(count_text)
    if count == 0:
        raise PaletteReadError(f"{path}: the file lists no colours")
    if count > LUT_SIZE:
        raise PaletteReadError(
            f"{path}: the file lists {count} colours, more than the {LUT_SIZE} "
            "a palette can hold"
        )
    body = lines[3:]
    if len(body) != count:
        raise PaletteReadError(
            f"{path}: the header promises {_plural(count, 'colour', 'colours')} "
            f"but the file has {_plural(len(body), 'colour line', 'colour lines')}"
        )
    colours = []
    for lineno, line in body:
        tokens = line.split()
        if len(tokens) != 3:
            raise PaletteReadError(
                f"{path}: line {lineno}: expected red, green and blue values, "
                f"found {line!r}"
            )
        colours.append(_parse_channels(tokens, path, lineno))
    return _opaque_set(colours, path)


#: An ACT file's optional trailer: colour count, then transparent index.
ACT_TRAILER_SIZE = 4
#: The trailer's "no transparent index" value.
ACT_NO_TRANSPARENCY = 0xFFFF


def _read_act(data: bytes, path: str) -> PaletteSet:
    """Adobe's `.act`: 256 RGB triples, optionally followed by a big-endian
    colour count and transparent index. The count truncates the table, and
    the transparent index (unless 0xFFFF) arrives with alpha 0."""
    if len(data) not in (BLOCK_SIZE, BLOCK_SIZE + ACT_TRAILER_SIZE):
        raise PaletteReadError(
            f"{path}: {len(data)} bytes is not an Adobe colour table (expected "
            f"{BLOCK_SIZE}, or {BLOCK_SIZE + ACT_TRAILER_SIZE} with a count)"
        )
    count, transparent = LUT_SIZE, ACT_NO_TRANSPARENCY
    if len(data) > BLOCK_SIZE:
        count, transparent = struct.unpack(">HH", data[BLOCK_SIZE:])
    if count == 0:
        raise PaletteReadError(f"{path}: the colour table says it holds no colours")
    if count > LUT_SIZE:
        raise PaletteReadError(
            f"{path}: the colour table claims {count} colours, more than the "
            f"{LUT_SIZE} it can hold"
        )
    entries = np.full((count, 4), 255, dtype=np.uint8)
    entries[:, :3] = np.frombuffer(data[: count * 3], dtype=np.uint8).reshape(count, 3)
    trns_length = None
    if transparent != ACT_NO_TRANSPARENCY:
        if transparent >= count:
            raise PaletteReadError(
                f"{path}: transparent index {transparent} is past the table's "
                f"{count} colours"
            )
        entries[transparent, 3] = 0
        trns_length = transparent + 1
    palette = Palette(entries=entries, trns_length=trns_length)
    return PaletteSet(palettes=(palette,), source=Path(path).name, block_labels=("0",))


#: The largest value a 6-bit VGA DAC channel holds.
VGA_MAX = 63


def _read_build_dat(data: bytes, path: str) -> PaletteSet:
    """A Build Engine `PALETTE.DAT`: 256 RGB triples of 6-bit VGA values,
    then shade and translucency tables this ignores. Each value is widened
    so 63, full intensity on the VGA DAC, becomes 255 rather than 252."""
    if len(data) < BLOCK_SIZE:
        raise PaletteReadError(
            f"{path}: not a Build palette: {len(data)} bytes, shorter than the "
            f"{BLOCK_SIZE}-byte colour table it starts with"
        )
    six = np.frombuffer(data, dtype=np.uint8, count=BLOCK_SIZE)
    over = np.flatnonzero(six > VGA_MAX)
    if over.size:
        at = int(over[0])
        raise PaletteReadError(
            f"{path}: not a Build palette: byte {at} is {six[at]}, above the "
            f"6-bit maximum {VGA_MAX}"
        )
    widened = (six << 2) | (six >> 4)
    palette = Palette.from_rgb_bytes(widened.tobytes())
    return PaletteSet(palettes=(palette,), source=Path(path).name, block_labels=("0",))


#: (label, extensions), mirroring `io/formats.py`'s house shape for dialog
#: filters, kept Qt-free so the window composes Qt's own filter syntax.
PALETTE_FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("WAD files", (".wad", ".iwad", ".pwad")),
    ("Raw and JASC palettes", (".pal", ".lmp", ".playpal")),
    ("GIMP palettes", (".gpl",)),
    ("Adobe colour tables", (".act",)),
    ("PNG images", (".png",)),
    ("Paint.NET palettes", (".txt",)),
    ("Build palettes", (".dat",)),
)


def palette_filter_string() -> str:
    """The Load Palette dialog filter: every source format, plus a combined
    entry and "All files", mirroring `formats.filter_string`."""
    every = " ".join(f"*{e}" for _label, exts in PALETTE_FORMATS for e in exts)
    parts = [f"All supported palettes ({every})"]
    parts += [
        f"{label} ({' '.join(f'*{e}' for e in exts)})"
        for label, exts in PALETTE_FORMATS
    ]
    parts.append("All files (*)")
    return ";;".join(parts)


def read_palettes(path: str | os.PathLike, *, pad_paintnet: bool = True) -> PaletteSet:
    """Read every palette block out of `path`. Never writes.

    Dispatches on extension: `.wad`/`.iwad`/`.pwad` for a PLAYPAL lump inside
    a WAD directory, `.pal`/`.lmp`/`.playpal` for raw packed-RGB blocks (or
    JASC text, for a `.pal` that starts with `JASC-PAL`), `.gpl` for GIMP,
    `.act` for Adobe, `.png` for another sprite's own PLTE/tRNS (no export
    step needed to reuse a palette that is already sitting in a sprite),
    `.txt` for Paint.NET's plain-text `aarrggbb` interchange format, and
    `.dat` for a Build Engine `PALETTE.DAT`'s 6-bit colour table.

    `pad_paintnet=False` reads a Paint.NET file at its own length (see
    `_read_paintnet_txt`); every other format ignores it.
    """
    path = Path(path)
    data = path.read_bytes()
    ext = path.suffix.lower()
    if ext in (".wad", ".iwad", ".pwad"):
        return _read_wad(data, str(path))
    if ext == ".png":
        return _read_png(data, str(path))
    if ext == ".pal" and _is_jasc(data):
        return _read_jasc(data, str(path))
    if ext in (".pal", ".lmp", ".playpal"):
        return _blocks_from_playpal(data, path.name)
    if ext == ".gpl":
        return _read_gpl(data, str(path))
    if ext == ".act":
        return _read_act(data, str(path))
    if ext == ".txt":
        return _read_paintnet_txt(data, str(path), pad=pad_paintnet)
    if ext == ".dat":
        return _read_build_dat(data, str(path))
    raise PaletteReadError(f"{path}: unrecognised palette file extension {ext!r}")


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------


class PaletteWriteError(Exception):
    """A palette could not be written to the requested file."""


#: (format id, dialog label, extensions) for Save Palette As. Two rows share
#: `.pal`: the filter picks between them, and a bare `.pal` means raw.
PALETTE_SAVE_FORMATS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("raw", "Raw palettes", (".pal", ".lmp")),
    ("jasc", "JASC palettes", (".pal",)),
    ("gpl", "GIMP palettes", (".gpl",)),
    ("act", "Adobe colour tables", (".act",)),
    ("paintnet", "Paint.NET palettes", (".txt",)),
)

#: What each format is called in a message.
_SAVE_FORMAT_NAMES = {
    "raw": "a raw palette",
    "jasc": "a JASC palette",
    "gpl": "a GIMP palette",
    "act": "an Adobe colour table",
    "paintnet": "a Paint.NET palette",
}

#: Formats that store no alpha at all, so every entry is written opaque.
_NO_ALPHA_FORMATS = ("raw", "jasc", "gpl")


def _filter_entry(label: str, exts: tuple[str, ...]) -> str:
    return f"{label} ({' '.join(f'*{e}' for e in exts)})"


def palette_save_filter_string() -> str:
    """The Save Palette As filter: one entry per writable format, no combined
    entry and no "All files", since saving has to be told which to write."""
    return ";;".join(
        _filter_entry(label, exts) for _fmt, label, exts in PALETTE_SAVE_FORMATS
    )


def save_filter_entry(fmt: str) -> str:
    """`fmt`'s own entry in `palette_save_filter_string`, for preselecting it."""
    for row_fmt, label, exts in PALETTE_SAVE_FORMATS:
        if row_fmt == fmt:
            return _filter_entry(label, exts)
    raise PaletteWriteError(f"unknown palette format {fmt!r}")


def save_format_name(fmt: str) -> str:
    """`fmt` as a user-facing noun phrase, e.g. "a GIMP palette"."""
    return _SAVE_FORMAT_NAMES[fmt]


def resolve_save_target(
    path: str | os.PathLike, selected_filter: str = ""
) -> tuple[Path, str]:
    """The file to write and the format to write it in.

    A name typed without an extension takes the chosen filter's first one.
    The extension then decides, except that a filter naming the extension too
    wins, which is how JASC and raw both live under `.pal`. An extension no
    format claims is refused rather than guessed.
    """
    path = Path(path)
    chosen = next(
        (
            (fmt, exts)
            for fmt, label, exts in PALETTE_SAVE_FORMATS
            if _filter_entry(label, exts) == selected_filter
        ),
        None,
    )
    if not path.suffix and chosen is not None:
        path = path.with_name(path.name + chosen[1][0])
    ext = path.suffix.lower()
    if chosen is not None and ext in chosen[1]:
        return path, chosen[0]
    for fmt, _label, exts in PALETTE_SAVE_FORMATS:
        if ext in exts:
            return path, fmt
    known = ", ".join(
        sorted({e for _fmt, _label, exts in PALETTE_SAVE_FORMATS for e in exts})
    )
    shown = ext or "no extension"
    raise PaletteWriteError(
        f"{path.name}: cannot save a palette as {shown}. Use one of {known}."
    )


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def save_losses(palette: Palette, fmt: str) -> tuple[str, ...]:
    """What writing `palette` as `fmt` cannot keep, one sentence each, or
    nothing when the file will hold it exactly. Answered before writing."""
    alphas = palette.alphas
    partial = int(np.count_nonzero((alphas != 0) & (alphas != 255)))
    transparent = palette.transparent_indices
    losses: list[str] = []
    if fmt in _NO_ALPHA_FORMATS:
        if transparent:
            losses.append(
                f"{_plural(len(transparent), 'transparent entry', 'transparent entries')} "
                "saved as opaque colour."
            )
        if partial:
            losses.append(
                f"{_plural(partial, 'partly transparent entry', 'partly transparent entries')} "
                "saved as opaque colour."
            )
    elif fmt == "act":
        if len(transparent) > 1:
            extra = len(transparent) - 1
            losses.append(
                f"Only index {transparent[0]} stays transparent; "
                f"{_plural(extra, 'other transparent entry', 'other transparent entries')} "
                "saved as opaque colour."
            )
        if partial:
            losses.append(
                f"{_plural(partial, 'partly transparent entry', 'partly transparent entries')} "
                "saved as opaque colour."
            )
    if fmt == "raw" and len(palette) < LUT_SIZE:
        losses.append(
            f"Padded from {len(palette)} to {LUT_SIZE} entries with black."
        )
    return tuple(losses)


def _raw_bytes(palette: Palette) -> bytes:
    """Exactly one 768-byte PLAYPAL-layout block, padded with black."""
    return palette.to_rgb_bytes().ljust(BLOCK_SIZE, b"\x00")


def _rgb_rows(palette: Palette) -> list[tuple[int, int, int]]:
    return [(int(r), int(g), int(b)) for r, g, b, _a in palette.entries]


def _gpl_bytes(palette: Palette, name: str) -> bytes:
    # A newline in the name would end the header line early.
    name = " ".join(name.split()) or "Untitled"
    lines = [GPL_MAGIC, f"Name: {name}", "#"]
    lines += [
        f"{r:3d} {g:3d} {b:3d}\tIndex {i}"
        for i, (r, g, b) in enumerate(_rgb_rows(palette))
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _jasc_bytes(palette: Palette) -> bytes:
    # CRLF, as Paint Shop Pro itself writes these files.
    lines = [JASC_MAGIC, JASC_VERSION, str(len(palette))]
    lines += [f"{r} {g} {b}" for r, g, b in _rgb_rows(palette)]
    return ("\r\n".join(lines) + "\r\n").encode("ascii")


def _act_bytes(palette: Palette) -> bytes:
    transparent = palette.transparent_index
    trailer = struct.pack(
        ">HH",
        len(palette),
        ACT_NO_TRANSPARENCY if transparent is None else transparent,
    )
    return _raw_bytes(palette) + trailer


def _paintnet_bytes(palette: Palette) -> bytes:
    lines = [
        "; paint.net Palette File",
        f"; {len(palette)} colours, one AARRGGBB value per line",
    ]
    lines += [f"{a:02X}{r:02X}{g:02X}{b:02X}" for r, g, b, a in palette.entries]
    return ("\n".join(lines) + "\n").encode("ascii")


def palette_bytes(palette: Palette, fmt: str, *, name: str = "") -> bytes:
    """`palette` encoded as `fmt`. `name` is the GIMP palette's `Name:`."""
    if fmt == "raw":
        return _raw_bytes(palette)
    if fmt == "jasc":
        return _jasc_bytes(palette)
    if fmt == "gpl":
        return _gpl_bytes(palette, name)
    if fmt == "act":
        return _act_bytes(palette)
    if fmt == "paintnet":
        return _paintnet_bytes(palette)
    raise PaletteWriteError(f"unknown palette format {fmt!r}")


def write_palette(
    path: str | os.PathLike, palette: Palette, fmt: str, *, name: str = ""
) -> tuple[str, ...]:
    """Write `palette` to `path` as `fmt`, atomically, and return what the
    format could not keep (`save_losses`)."""
    data = palette_bytes(palette, fmt, name=name)
    atomic.write_bytes(path, data)
    return save_losses(palette, fmt)


__all__ = [
    "PALETTE_SAVE_FORMATS",
    "PaletteReadError",
    "PaletteSet",
    "PaletteWriteError",
    "palette_bytes",
    "palette_filter_string",
    "palette_save_filter_string",
    "read_palettes",
    "resolve_save_target",
    "save_filter_entry",
    "save_format_name",
    "save_losses",
    "write_palette",
]
