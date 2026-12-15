"""Reads the two facts the macOS build needs from a Mach-O file: whether a file
is one, and the oldest macOS each architecture slice says it runs on.

**The minimum is a load command, not a guess from the wheel's tag.** A wheel
tagged `macosx_11_0` can carry a binary built for 14.0, and a bundle's floor
is the highest minimum anything in it declares, so the spec reads every
bundled binary rather than trusting the tags. `LC_BUILD_VERSION` (current
toolchains) and the older `LC_VERSION_MIN_MACOSX` both carry it.

The standard library is enough for this, so the build needs no Mach-O
library for it and the parser is tested on Linux over synthetic headers.

    python -m tools.macho dist/daubED/_internal

prints each bundled binary's minimum and the bundle's floor.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from pathlib import Path

MH_MAGIC = 0xFEEDFACE
MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
FAT_MAGIC_64 = 0xCAFEBABF
#: Java class files share the fat magic; their next word is a class-file
#: version of 45 or more, where a fat header holds a small slice count.
_MAX_FAT_SLICES = 30

LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
PLATFORM_MACOS = 1

CPU_ARCH_ABI64 = 0x01000000
CPU_TYPE_X86 = 7
CPU_TYPE_ARM = 12
ARCH_NAMES = {
    CPU_TYPE_X86 | CPU_ARCH_ABI64: "x86_64",
    CPU_TYPE_ARM | CPU_ARCH_ABI64: "arm64",
    CPU_TYPE_X86: "i386",
    CPU_TYPE_ARM: "arm",
}


class MachOError(ValueError):
    """A file that starts like Mach-O but cannot be read as one."""


def _magic(head: bytes) -> tuple[int, str] | None:
    if len(head) < 8:
        return None
    for order in ("<", ">"):
        (value,) = struct.unpack(order + "I", head[:4])
        if value in (MH_MAGIC, MH_MAGIC_64):
            return value, order
    (value, count) = struct.unpack(">II", head[:8])
    if value in (FAT_MAGIC, FAT_MAGIC_64) and 0 < count <= _MAX_FAT_SLICES:
        return value, ">"
    return None


def is_macho(path: Path) -> bool:
    """True when `path` is a regular file holding a thin or fat Mach-O image.
    A fat file counts only when its first slice is one: a fat static archive
    holds `!<arch>` slices."""
    try:
        with open(path, "rb") as handle:
            found = _magic(handle.read(8))
            if found is None:
                return False
            if found[0] in (MH_MAGIC, MH_MAGIC_64):
                return True
            entry = handle.read(32 if found[0] == FAT_MAGIC_64 else 20)
            offset_format = ">8xQ" if found[0] == FAT_MAGIC_64 else ">8xI"
            if len(entry) < struct.calcsize(offset_format):
                return False
            (offset,) = struct.unpack_from(offset_format, entry)
            handle.seek(offset)
            slice_magic = _magic(handle.read(8))
            return slice_magic is not None and slice_magic[0] in (MH_MAGIC, MH_MAGIC_64)
    except (IsADirectoryError, FileNotFoundError, PermissionError):
        return False


def _version(packed: int) -> str:
    major, minor, patch = packed >> 16, (packed >> 8) & 0xFF, packed & 0xFF
    return f"{major}.{minor}.{patch}" if patch else f"{major}.{minor}"


def _thin_minimum(data: bytes, offset: int) -> tuple[str, str | None]:
    """The slice at `offset`: its architecture name and declared macOS minimum."""
    found = _magic(data[offset : offset + 8])
    if found is None or found[0] not in (MH_MAGIC, MH_MAGIC_64):
        raise MachOError(f"no thin Mach-O header at offset {offset}")
    magic, order = found
    header = struct.Struct(order + "7I")
    if offset + header.size > len(data):
        raise MachOError("truncated Mach-O header")
    _, cputype, _, _, ncmds, _, _ = header.unpack_from(data, offset)
    position = offset + (32 if magic == MH_MAGIC_64 else 28)
    minimum: str | None = None
    for _ in range(ncmds):
        if position + 8 > len(data):
            raise MachOError("load commands run past the end of the file")
        cmd, size = struct.unpack_from(order + "II", data, position)
        if size < 8:
            raise MachOError(f"load command {cmd:#x} has size {size}")
        if position + size > len(data):
            raise MachOError(f"load command {cmd:#x} runs past the end of the file")
        needed = {LC_BUILD_VERSION: 16, LC_VERSION_MIN_MACOSX: 12}.get(cmd, 8)
        if size < needed:
            raise MachOError(f"load command {cmd:#x} has size {size}, under {needed}")
        if cmd == LC_BUILD_VERSION:
            platform, minos = struct.unpack_from(order + "II", data, position + 8)
            if platform == PLATFORM_MACOS:
                minimum = _version(minos)
        elif cmd == LC_VERSION_MIN_MACOSX:
            (version,) = struct.unpack_from(order + "I", data, position + 8)
            minimum = _version(version)
        position += size
    return ARCH_NAMES.get(cputype, f"cpu{cputype:#x}"), minimum


def minimums(path: Path) -> dict[str, str | None]:
    """Each architecture slice of `path` to the macOS version it declares as its
    minimum, or None when it declares none. Raises `MachOError` for a file
    that is not Mach-O."""
    data = Path(path).read_bytes()
    found = _magic(data[:8])
    if found is None:
        raise MachOError(f"{path} is not a Mach-O file")
    magic, _ = found
    if magic in (MH_MAGIC, MH_MAGIC_64):
        arch, minimum = _thin_minimum(data, 0)
        return {arch: minimum}
    (count,) = struct.unpack_from(">I", data, 4)
    entry = struct.Struct(">IIQQII" if magic == FAT_MAGIC_64 else ">IIIII")
    if 8 + count * entry.size > len(data):
        raise MachOError(f"{path}'s fat header lists {count} slices past the end of the file")
    result: dict[str, str | None] = {}
    for index in range(count):
        fields = entry.unpack_from(data, 8 + index * entry.size)
        arch, minimum = _thin_minimum(data, fields[2])
        result[arch] = minimum
    return result


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def floor(paths: Iterable[Path], arch: str = "arm64") -> tuple[str | None, list[str]]:
    """The highest `arch` minimum over `paths`, and one report line per file:
    `<minimum or ->  <path>`. A file with no `arch` slice is reported as such
    and does not count; the caller decides whether that is an error."""
    best: str | None = None
    lines: list[str] = []
    for path in sorted(paths, key=str):
        slices = minimums(path)
        if arch not in slices:
            lines.append(f"no {arch}  {path} ({', '.join(sorted(slices))})")
            continue
        minimum = slices[arch]
        lines.append(f"{minimum or '-':>8}  {path}")
        if minimum is not None and (best is None or version_key(minimum) > version_key(best)):
            best = minimum
    return best, lines


def bundle_machos(root: Path) -> list[Path]:
    """Every regular Mach-O file under `root`, symlinks skipped, sorted."""
    return sorted(
        path for path in Path(root).rglob("*") if not path.is_symlink() and is_macho(path)
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Print the macOS minimum of every Mach-O file under a directory, and "
        "the highest of them for one architecture."
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--arch", default="arm64")
    args = parser.parse_args(argv)
    best, lines = floor(bundle_machos(args.root), args.arch)
    for line in lines:
        print(line)
    print(f"floor: {best or 'none'}")
    return 0 if best is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
