"""Licence texts for what a frozen build bundles from the build host rather
than from a wheel: the CPython runtime and stdlib, and every system shared
library PyInstaller copies in because a bundled binary links against it.

**These ship inside the bundle, so their notices must ship with them.**
`tools/collect_licenses.py` covers wheels through their dist-info metadata;
`libpython3.11.so.1.0`, `libssl.so.3`, `libffi.so.8` and the rest come from
no wheel, so they need a second source. (What a wheel's binaries carry beyond
its own licence file, such as ICU in PyQt5-Qt5, is `tools/qt_notices.py`'s.)

**That source is the build host's own package database.** The binaries are
copied off the host at build time, so the matching notice is the owning
Debian package's `/usr/share/doc/<package>/copyright`, for the version that
was actually bundled, plus every `/usr/share/common-licenses/<name>` that
file cites rather than inlines (libssl3's, for one, holds no Apache text of
its own). Checked-in copies would go stale on every host upgrade with nothing
to say so. A host without `dpkg-query` cannot source them and stops the build.

**Owner lookup has to try both sides of usrmerge.** A library resolved under
`/usr/lib/x86_64-linux-gnu/` is often recorded by its package under
`/lib/x86_64-linux-gnu/` instead (libbz2, liblzma and others on Debian 12),
so `dpkg-query -S` on the resolved path alone finds no owner. Queries use
exact paths only: a glob picks the wrong package (`*/libgcc_s.so.1` answers
libx32gcc-s1, seen while the bundle still carried libgcc_s).

Everything lands flat in the same `third-party/` directory as the wheels'
texts, with origin carried by name prefix: `debian-<package>-copyright`,
`common-licenses-<name>` and `python-LICENSE.txt`. `HOST-LIBRARIES.txt`
there is the index, one line per bundled host binary:

    <path relative to the contents directory>\\t<package>\\t<text>,<text>,...

and is what `tools/verify_frozen_build.py` and `tools/verify_appdir.py`
check the finished bundle against.

**Windows has no package database, so its texts come from a checked-in
table.** A host binary there is one of the python.org runtime's own files
(`python311.dll`, the stdlib `.pyd` modules, OpenSSL, libffi, the Visual C++
runtime), and `WINDOWS_RUNTIME` names, by exact file name, the texts that
cover each: the install's own `LICENSE.txt` (PSF licence plus the conditions
for the files that build redistributes, OpenSSL's and libffi's among them),
CPython's "incorporated software" notices for the exact version, and
`MSVC-RUNTIME.txt` for Microsoft's runtime. The notices are checked in under
`packaging/notices/supplements/runtime-cpython/`, the Microsoft statement
under `runtime-win32/`. A binary the table does not name, or one from outside
the Python install, is a gap printed by name.

**macOS works the same way, from `DARWIN_RUNTIME`.** The build interpreter is
python.org's framework build, whose own files a bundle carries are the
`Python` library, OpenSSL's two dylibs and the standard library's extension
modules (any file from the install's `lib-dynload`, since what they link
statically is CPython's own incorporated software and what they link
dynamically either comes from `/usr/lib`, which is never bundled, or is a
bundled dylib that needs its own row). Its `LICENSE.txt` is the plain PSF
text, and OpenSSL's licence is in the incorporated-software notices, which
name the macOS installer's copy. A Homebrew-linked interpreter's libraries
sit outside the install and are gaps by name.
"""

from __future__ import annotations

import csv
import os
import posixpath
import re
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePath

from tools.shared_objects import bundled_shared_object

MANIFEST_NAME = "HOST-LIBRARIES.txt"
PYTHON_LICENCE_NAME = "python-LICENSE.txt"
MSVC_RUNTIME_NAME = "MSVC-RUNTIME.txt"
RUNTIME_PACKAGE = "python.org-runtime"
_SUPPLEMENTS = Path(__file__).resolve().parent.parent / "packaging" / "notices" / "supplements"
CPYTHON_SUPPLEMENTS = _SUPPLEMENTS / "runtime-cpython"
WINDOWS_SUPPLEMENTS = _SUPPLEMENTS / "runtime-win32"
#: The section python.org's Windows `LICENSE.txt` adds for the files it ships.
WINDOWS_LICENCE_HEADING = "Additional Conditions for this Windows binary build"
_MSVC_RUNTIME_PREFIXES = ("vcruntime140", "msvcp140", "concrt140")

_RUNTIME = ("python", "cpython")
_STDLIB_EXTENSIONS = (
    "_asyncio", "_bz2", "_ctypes", "_decimal", "_elementtree", "_hashlib", "_lzma",
    "_msi", "_multiprocessing", "_overlapped", "_queue", "_socket", "_sqlite3", "_ssl",
    "_uuid", "_zoneinfo", "pyexpat", "select", "unicodedata", "winsound",
)  # fmt: skip
#: Lowercased file name of each python.org runtime file a Windows bundle may
#: carry, to the texts covering it: "python" is the install's LICENSE.txt,
#: "cpython" the incorporated-software notices, "msvc" MSVC-RUNTIME.txt.
WINDOWS_RUNTIME: dict[str, tuple[str, ...]] = {
    "python311.dll": _RUNTIME,
    "python3.dll": _RUNTIME,
    "libcrypto-3.dll": _RUNTIME,
    "libssl-3.dll": _RUNTIME,
    "libffi-8.dll": _RUNTIME,
    "sqlite3.dll": _RUNTIME,
    "vcruntime140.dll": (*_RUNTIME, "msvc"),
    "vcruntime140_1.dll": (*_RUNTIME, "msvc"),
    **{f"{name}.pyd": _RUNTIME for name in _STDLIB_EXTENSIONS},
}
#: The same for a macOS bundle, beside the `lib-dynload` rule. `Python` is
#: the framework's runtime library; `libpython3.11.dylib` is the install's
#: symlink to it, should PyInstaller ever collect it by that name.
DARWIN_RUNTIME: dict[str, tuple[str, ...]] = {
    "python": _RUNTIME,
    "libpython3.11.dylib": _RUNTIME,
    "libssl.3.dylib": _RUNTIME,
    "libcrypto.3.dylib": _RUNTIME,
}
_RUNTIME_TABLES = {"win32": "WINDOWS_RUNTIME", "darwin": "DARWIN_RUNTIME"}

# Quotes, backticks, `;` and `,` fall outside the class, so every quoted form
# Debian copyright files use ends the name cleanly; a brace list is expanded.
_CITATION_RE = re.compile(r"/usr/share/common-licenses/(\{[^}]*\}|[A-Za-z0-9.+-]+)")
_USRMERGE_DIRS = ("bin", "sbin", "lib", "lib32", "lib64", "libx32")
# Bundle subdirectories that never hold a host binary.
_OWN_DIRECTORIES = ("daubed", "third-party")

Query = Callable[[list[Path]], dict[Path, tuple[str, ...]]]


class DpkgQueryError(Exception):
    """dpkg-query ran but failed for a reason other than a path it does not know."""


@dataclass(frozen=True)
class HostLicences:
    files: dict[str, bytes]
    gaps: list[str]


def _dpkg_owners(paths: list[Path]) -> dict[Path, tuple[str, ...]]:
    """Owning packages per path, from one `dpkg-query -S` call. A path dpkg
    does not know is absent. Lets `FileNotFoundError` (no dpkg) propagate."""
    if not paths:
        return {}
    result = subprocess.run(
        ["dpkg-query", "-S", *map(str, paths)],
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    # Exit 1 only means some path matched nothing.
    if result.returncode not in (0, 1):
        raise DpkgQueryError(result.stderr.strip() or f"exit {result.returncode}")
    return parse_dpkg_search(result.stdout)


def parse_dpkg_search(stdout: str) -> dict[Path, tuple[str, ...]]:
    owners: dict[Path, tuple[str, ...]] = {}
    for line in stdout.splitlines():
        if line.startswith(("diversion by ", "local diversion ")) or ": " not in line:
            continue
        packages, path = line.split(": ", 1)
        names = sorted({p.strip().split(":", 1)[0] for p in packages.split(", ") if p.strip()})
        owners[Path(path)] = tuple(names)
    return owners


def _usrmerge_alias(path: Path) -> Path | None:
    parts = path.parts
    if len(parts) > 2 and parts[1] == "usr" and parts[2] in _USRMERGE_DIRS:
        return Path("/", *parts[2:])
    if len(parts) > 1 and parts[1] in _USRMERGE_DIRS:
        return Path("/usr", *parts[1:])
    return None


def _candidates(src: Path) -> list[Path]:
    found: list[Path] = []
    for path in (src.resolve(), Path(os.path.abspath(src))):
        for candidate in (path, _usrmerge_alias(path)):
            if candidate is not None and candidate not in found:
                found.append(candidate)
    return found


def owning_packages(
    srcs: Iterable[Path], query: Query = _dpkg_owners
) -> dict[Path, tuple[str, ...]]:
    """Each source's owners from the first candidate path any package claims:
    empty when none does, more than one when the claim is ambiguous."""
    candidates = {src: _candidates(src) for src in srcs}
    known = query([c for cs in candidates.values() for c in dict.fromkeys(cs)])
    return {src: next((known[c] for c in cs if known.get(c)), ()) for src, cs in candidates.items()}


def host_binaries(binaries: Iterable[tuple], site_packages: Path) -> list[tuple[str, Path]]:
    """`(dest, src)` for each PyInstaller TOC entry that is not wheel content."""
    site = site_packages.resolve()
    host: list[tuple[str, Path]] = []
    for dest, src, typecode in binaries:
        # A SYMLINK entry's source is the link target inside the bundle.
        if not src or typecode == "SYMLINK":
            continue
        if Path(src).resolve().is_relative_to(site):
            continue
        host.append((Path(dest).as_posix(), Path(src)))
    return sorted(host)


def cited_licences(copyright_text: str) -> list[str]:
    """The `/usr/share/common-licenses/` names a Debian copyright file cites."""
    names: list[str] = []
    for match in _CITATION_RE.finditer(copyright_text):
        token = match.group(1)
        parts = token[1:-1].split(",") if token.startswith("{") else [token]
        for part in parts:
            # One trailing dot ends a sentence; `LGPL-2.1` keeps its own.
            name = part.strip().removesuffix(".")
            if name and name not in names:
                names.append(name)
    return names


def _package_texts(package: str, doc_root: Path) -> tuple[dict[str, bytes], list[str]]:
    copyright_path = doc_root / "doc" / package / "copyright"
    if not copyright_path.is_file():
        return {}, [f"package {package} has no {copyright_path}"]
    data = copyright_path.read_bytes()
    files = {f"debian-{package}-copyright": data}
    gaps: list[str] = []
    for name in cited_licences(data.decode("utf-8", errors="replace")):
        cited = doc_root / "common-licenses" / name
        if cited.is_file():
            files[f"common-licenses-{name}"] = cited.read_bytes()
        else:
            gaps.append(f"{copyright_path} cites {cited}, which is not a file")
    return files, gaps


def _manifest(entries: list[tuple[str, str, list[str]]], platform: str = "linux") -> bytes:
    builds = {"win32": "Windows build", "darwin": "macOS framework build"}
    origin = (
        f"where it came from ({RUNTIME_PACKAGE}: the python.org {builds[platform]})"
        if platform in builds
        else "the Debian package it came from"
    )
    lines = [
        "# Licence texts for the files this bundle carries from the build host rather",
        "# than from a Python wheel. One line per file: its path inside the bundle's",
        f"# contents directory, {origin}, and the texts in this",
        f"# directory that cover it. {PYTHON_LICENCE_NAME} covers the bundled Python",
        "# standard library as a whole.",
    ]
    lines += [f"{dest}\t{package}\t{','.join(texts)}" for dest, package, texts in entries]
    return ("\n".join(lines) + "\n").encode()


class ManifestError(ValueError):
    pass


def parse_manifest(text: str) -> dict[str, tuple[str, list[str]]]:
    entries: dict[str, tuple[str, list[str]]] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise ManifestError(f"{MANIFEST_NAME} line {number} is not three tab-separated fields")
        dest, package, texts = fields
        entries[dest] = (package, [t for t in texts.split(",") if t])
    return entries


def _host_collection(
    binaries: Iterable[tuple],
    site_packages: Path,
    stdlib_dir: Path,
    doc_root: Path = Path("/usr/share"),
    query: Query = _dpkg_owners,
) -> tuple[dict[str, bytes], list[str]]:
    files: dict[str, bytes] = {}
    gaps: list[str] = []

    # The stdlib ships in every build, whatever the TOC lists.
    python_licence = stdlib_dir / "LICENSE.txt"
    if python_licence.is_file():
        files[PYTHON_LICENCE_NAME] = python_licence.read_bytes()
    else:
        gaps.append(f"no Python licence text at {python_licence}")

    host = host_binaries(binaries, site_packages)
    try:
        owners = owning_packages([src for _, src in host], query)
    except FileNotFoundError:
        gaps.append(
            f"no dpkg-query on this build host, so the licences of {len(host)} bundled"
            " system libraries cannot be found"
        )
        return files, gaps
    except DpkgQueryError as error:
        gaps.append(f"dpkg-query failed: {error}")
        return files, gaps

    entries: list[tuple[str, str, list[str]]] = []
    package_texts: dict[str, list[str]] = {}
    for dest, src in host:
        found = owners[src]
        if not found:
            gaps.append(f"{dest} ({src}) belongs to no installed package")
            continue
        if len(found) > 1:
            gaps.append(f"{dest} ({src}) is claimed by several packages: {', '.join(found)}")
            continue
        (package,) = found
        if package not in package_texts:
            texts, text_gaps = _package_texts(package, doc_root)
            files.update(texts)
            gaps += text_gaps
            package_texts[package] = list(texts)
        entries.append((dest, package, package_texts[package]))
    files[MANIFEST_NAME] = _manifest(entries)
    return files, gaps


def cpython_notices_name(version: str) -> str:
    return f"cpython-{version}-incorporated-software.txt"


def _runtime_texts(kinds: tuple[str, ...], version: str) -> list[str]:
    names = {
        "python": PYTHON_LICENCE_NAME,
        "cpython": cpython_notices_name(version),
        "msvc": MSVC_RUNTIME_NAME,
    }
    return [names[kind] for kind in kinds]


def _stdlib_subdir(version: str) -> PurePath:
    # The framework build's stdlib, relative to its prefix: lib/python3.11.
    return PurePath("lib", "python" + ".".join(version.split(".")[:2]))


def _runtime_licence(
    base_prefix: Path, version: str, platform: str
) -> tuple[bytes | None, str | None]:
    # python.org's Windows build has no Lib/LICENSE.txt; its text sits at the
    # install's root and adds the conditions for the files that build ships.
    if platform == "win32":
        path = base_prefix / "LICENSE.txt"
    else:
        path = base_prefix / _stdlib_subdir(version) / "LICENSE.txt"
    if not path.is_file():
        return None, f"no Python licence text at {path}"
    data = path.read_bytes()
    if platform == "win32" and WINDOWS_LICENCE_HEADING.encode() not in data:
        return None, (
            f"{path} lacks the section {WINDOWS_LICENCE_HEADING!r}, so it is not"
            " python.org's Windows licence text and does not cover the runtime it ships"
        )
    return data, None


def _runtime_kinds(name: str, src: Path, dynload: Path, platform: str) -> tuple[str, ...] | None:
    if platform == "win32":
        return WINDOWS_RUNTIME.get(name.lower())
    if src.parent == dynload:
        return _RUNTIME
    return DARWIN_RUNTIME.get(name.lower())


def _runtime_collection(
    binaries: Iterable[tuple],
    site_packages: Path,
    base_prefix: Path,
    version: str,
    platform: str,
    cpython_dir: Path = CPYTHON_SUPPLEMENTS,
    win32_dir: Path = WINDOWS_SUPPLEMENTS,
) -> tuple[dict[str, bytes], list[str]]:
    """The Windows and macOS counterpart of `_host_collection`. With no
    package database to ask, a host binary is covered only when it came from
    the interpreter's own install and the platform's table names it; anything
    else is a gap by name, so a failed build prints the whole inventory at
    once."""
    files: dict[str, bytes] = {}
    gaps: list[str] = []

    licence, gap = _runtime_licence(base_prefix, version, platform)
    if licence is not None:
        files[PYTHON_LICENCE_NAME] = licence
    else:
        gaps.append(gap)

    cpython = cpython_dir / cpython_notices_name(version)
    if cpython.is_file():
        files[cpython.name] = cpython.read_bytes()
    else:
        gaps.append(
            f"no {cpython} for this interpreter; generate it with"
            f" `python tools/collect_licenses.py --regenerate-cpython-notices {version}`"
        )
    if platform == "win32":
        msvc = win32_dir / MSVC_RUNTIME_NAME
        if msvc.is_file():
            files[MSVC_RUNTIME_NAME] = msvc.read_bytes()
        else:
            gaps.append(f"no {msvc}")

    base = base_prefix.resolve()
    dynload = base / _stdlib_subdir(version) / "lib-dynload"
    table = _RUNTIME_TABLES[platform]
    entries: list[tuple[str, str, list[str]]] = []
    for dest, src in host_binaries(binaries, site_packages):
        name = PurePath(dest).name
        resolved = Path(src).resolve()
        if not resolved.is_relative_to(base):
            gaps.append(f"{dest} ({src}) is in no wheel and not from the Python install at {base}")
            continue
        kinds = _runtime_kinds(name, resolved, dynload, platform)
        if kinds is None:
            gaps.append(
                f"{dest} ({src}) comes from the Python install but tools/host_licences.py's"
                f" {table} does not say which texts cover it"
            )
            continue
        entries.append((dest, RUNTIME_PACKAGE, _runtime_texts(kinds, version)))
    files[MANIFEST_NAME] = _manifest(entries, platform)
    return files, gaps


def plan_host_licences(
    binaries: Iterable[tuple], site_packages: Path, platform: str = sys.platform
) -> HostLicences:
    """What a frozen build must ship for its host binaries, and every gap.
    `binaries` is PyInstaller's `Analysis.binaries`."""
    if platform == "linux":
        stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
        files, gaps = _host_collection(binaries, site_packages, stdlib_dir)
    elif platform in _RUNTIME_TABLES:
        version = "{}.{}.{}".format(*sys.version_info[:3])
        files, gaps = _runtime_collection(
            binaries, site_packages, Path(sys.base_prefix), version, platform
        )
    else:
        files, gaps = {}, [f"no host-licence rule for platform {platform!r}"]
    return HostLicences(files, gaps)


def msvc_runtime_errors(contents: Path) -> list[str]:
    """A Microsoft C++ runtime file anywhere in a bundle, wheel content
    included, needs `MSVC-RUNTIME.txt` beside the other texts: no wheel's own
    licence file names it (numpy's Windows wheel carries one under a hashed
    name)."""
    if (contents / "third-party" / MSVC_RUNTIME_NAME).is_file():
        return []
    return [
        f"{path.relative_to(contents).as_posix()} is a Microsoft C++ runtime file and"
        f" third-party/{MSVC_RUNTIME_NAME} is missing"
        for path in sorted(contents.rglob("*"))
        if path.is_file() and path.name.lower().startswith(_MSVC_RUNTIME_PREFIXES)
    ]


def write_host_licences(plan: HostLicences, out_dir: Path) -> list[str]:
    """Write the collected texts, returning their gaps plus any refusal. An existing
    file with other bytes is refused, never overwritten, so this collector and
    the wheel one cannot silently clobber each other."""
    gaps = list(plan.gaps)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in plan.files.items():
        target = out_dir / name
        if target.exists():
            if not target.is_file() or target.read_bytes() != data:
                gaps.append(f"{target} already exists with other content; not overwritten")
            continue
        target.write_bytes(data)
    return gaps


def _path_key(path: str, platform: str) -> str:
    # Windows names are case-blind, and PyInstaller names a dependency DLL as
    # the importer spells it (`MSVCP140.dll`), not as the wheel's RECORD does.
    key = posixpath.normpath(path.replace("\\", "/"))
    return key.lower() if platform == "win32" else key


def _record_paths(site_packages: Path, platform: str = sys.platform) -> set[str]:
    paths: set[str] = set()
    for record in site_packages.glob("*.dist-info/RECORD"):
        with record.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if row:
                    paths.add(_path_key(row[0], platform))
    return paths


def uncovered_binaries(
    contents: Path, site_packages: Path, platform: str = sys.platform
) -> list[str]:
    """Shared objects in a bundle's contents directory that no wheel's
    `RECORD` lists, as contents-relative paths. Symlinks are skipped."""
    in_wheels = _record_paths(site_packages, platform)
    found: list[str] = []
    for directory, subdirs, names in os.walk(contents):
        here = Path(directory)
        if here == contents:
            subdirs[:] = [d for d in subdirs if d not in _OWN_DIRECTORIES]
        for name in names:
            path = here / name
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(contents).as_posix()
            if not bundled_shared_object(path, relative, platform):
                continue
            if _path_key(relative, platform) not in in_wheels:
                found.append(relative)
    return sorted(found)


def host_licence_errors(third_party: Path, uncovered: list[str]) -> list[str]:
    """What a bundle lacks for its host binaries. A manifest line for a file
    the bundle does not hold is fine: PyInstaller can dedupe a TOC entry."""
    errors: list[str] = []
    if not (third_party / PYTHON_LICENCE_NAME).is_file():
        errors.append(f"{third_party} lacks {PYTHON_LICENCE_NAME}")
    manifest_path = third_party / MANIFEST_NAME
    if not manifest_path.is_file():
        errors.append(f"{third_party} lacks {MANIFEST_NAME}")
        return errors
    try:
        manifest = parse_manifest(manifest_path.read_text(encoding="utf-8"))
    except ManifestError as error:
        return errors + [str(error)]
    errors += [
        f"{path} is in no wheel's RECORD and not in {MANIFEST_NAME}"
        for path in uncovered
        if path not in manifest
    ]
    errors += [
        f"{MANIFEST_NAME} names no licence text for {dest}"
        for dest, (_, texts) in sorted(manifest.items())
        if not texts
    ]
    named = sorted({text for _, texts in manifest.values() for text in texts})
    errors += [
        f"{MANIFEST_NAME} names {text}, which {third_party} lacks"
        for text in named
        if not (third_party / text).is_file()
    ]
    return errors
