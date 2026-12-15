#!/usr/bin/env python3
"""Copies each installed dependency's licence text out of its package
metadata, for shipping alongside a frozen build.

**This is a distribution obligation, not a nicety.** daubED is
GPL-3.0-or-later because PyQt5 is, and a bundle that carries PyQt5, numpy and
Pillow inside it has to carry their licence texts too. A package with neither
a licence file nor a licence classifier is reported by name as a gap.

`packaging/daubed.spec` runs this itself, through `bundle_gaps` and
`collect_for_bundle`: it checks for gaps before PyInstaller's analysis and
stops the build on any, then writes the texts into the onedir's
`_internal/third-party/`, which the AppImage copies rather than collecting
again. The command line remains for a manual run, where `--strict` turns a
gap into a non-zero exit.

Platform-independent, so it lives in tools/ rather than packaging/: any
distribution format needs the same directory of texts. What a bundle carries
from no wheel at all (the Python runtime, system shared libraries) is
`tools/host_licences.py`'s job, writing into the same directory.

    .venv/bin/python3 tools/collect_licenses.py --strict --out build/third-party

**A wheel with a native Rust extension carries more than its own licence.**
`resvg_py`'s `.so` is built from some seventy crates (resvg, usvg, tiny-skia,
fontdb and their dependencies, under permissive licences such as MIT,
Apache-2.0, BSD and Zlib), whose notices have to travel with a binary, while
the wheel ships only the binding's own `LICENSE`. It does ship a CycloneDX
SBOM in `dist-info/sboms/` naming every crate, so the crates' texts are
fetched once from crates.io into a checked-in file under `packaging/notices/`
and copied into the bundle from there. A wheel whose SBOM names a crate that
file does not cover is a gap (what an upgraded wheel looks like until the file
is regenerated), and so is a wheel known to link crates that stops shipping an
SBOM:

    .venv/bin/python3 tools/collect_licenses.py --regenerate-crate-notices

Regenerating refuses a crate whose archive carries only a pointer to its
licence rather than the text; its text then goes under
`packaging/notices/supplements/<crate>-<version>/`.

**A wheel can also ship binaries whose own third-party code its licence file
does not mention.** PyQt5-Qt5's only text is Qt's LGPL-3, while it carries ICU
and Qt libraries with components such as pcre2 and harfbuzz-ng built in. Such
a wheel is listed in `KNOWN_SUPPLEMENTED` with the files
`packaging/notices/supplements/wheels/<dist-info stem>/` must hold, and those
ship beside its own licence; a listed wheel missing any of them for its
installed version is a gap, so an upgrade stops the build until
`tools/qt_notices.py --regenerate` is rerun and reviewed. Nothing else there
ships: `extra/` is generator input.

**Some notices live in daubED's own source, as comments**, beside code or
colours adapted from an MIT-licensed project. Bytecode drops comments, so a
bundle would otherwise carry the adapted work without its notice.
`IN_SOURCE_NOTICES` names each block, and every bundle gets them, uncommented,
in `daubed-in-source-notices.txt`. A block whose copyright line or MIT
permission sentence cannot be found is a gap, so an edited comment stops the
build rather than shipping a truncated notice.

**The CPython notices a Windows bundle needs are generated, per version**, from
the "Licenses and Acknowledgements for Incorporated Software" section of
CPython's `Doc/license.rst` at the interpreter's release tag
(`tools/host_licences.py` has why):

    .venv/bin/python3 tools/collect_licenses.py --regenerate-cpython-notices 3.11.9
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sysconfig
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SITE_PACKAGES = ROOT / ".venv" / "lib" / "python3.11" / "site-packages"
NOTICES_DIR = ROOT / "packaging" / "notices"
RUNTIME_CPYTHON_DIR = NOTICES_DIR / "supplements" / "runtime-cpython"
IN_SOURCE_NOTICES_NAME = "daubed-in-source-notices.txt"
#: Comment blocks in daubed's source that carry a third-party notice:
#: (file, what it covers, the block's first line, its last line).
IN_SOURCE_NOTICES = (
    (
        "daubed/ui/themes.py",
        "The Solarized colour palette, used by the Solarized themes",
        "Copyright (c) 2011 Ethan Schoonover",
        "USE OR OTHER DEALINGS IN THE SOFTWARE.",
    ),
    (
        "daubed/core/gradient_map.py",
        "The channel formulas of pdn-gradientmapping, used by Gradient Map",
        "Copyright (c) 2007, 2016 Zach Walker",
        "USE OR OTHER DEALINGS IN THE SOFTWARE.",
    ),
)
_MIT_PERMISSION = "permission is hereby granted, free of charge"
_CPYTHON_LICENSE_URL = "https://raw.githubusercontent.com/python/cpython/v{version}/Doc/license.rst"
_CPYTHON_SECTION = "Licenses and Acknowledgements for Incorporated Software"

_LICENCE_FILE_RE = re.compile(r"^(LICENSE|LICENCE|COPYING)([._-].*)?$", re.IGNORECASE)
# A crate's top-level notice files; NOTICE matters because Apache-2.0 4(d)
# requires a bundled NOTICE file to travel with the binary too.
_CRATE_NOTICE_RE = re.compile(
    r"^(LICEN[SC]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE)S?([._-].*)?$", re.IGNORECASE
)
_CRATE_HEADER_RE = re.compile(r"^==== (\S+) (\S+) \((.*)\) ====$", re.MULTILINE)
_CRATE_URL = "https://static.crates.io/crates/{name}/{name}-{version}.crate"
#: Runtime wheels known to link crates: one that stops shipping its SBOM must
#: fail the build, not read as having nothing to declare.
KNOWN_CRATE_LINKING = frozenset({"resvg-py"})
#: Runtime wheels whose binaries carry third-party code their licence file
#: does not cover, and the files their version's supplement directory must
#: hold. Only these ship, so a stray file there never reaches a bundle.
KNOWN_SUPPLEMENTED = {"pyqt5-qt5": ("QT-THIRD-PARTY.txt", "ICU-56.1-license.html")}
#: A phrase only the full text of each licence carries, lowercased with
#: whitespace collapsed, so a one-line "licensed under X" pointer matches none.
_FULL_TEXT_MARKERS = {
    "MIT": "permission is hereby granted, free of charge",
    "Apache-2.0": "terms and conditions for use, reproduction, and distribution",
    "BSD-2-Clause": "redistribution and use in source and binary forms",
    "BSD-3-Clause": "redistribution and use in source and binary forms",
    "Zlib": "altered source versions must be plainly marked as such",
    "Unlicense": "this is free and unencumbered software released into the public domain",
    "0BSD": "permission to use, copy, modify, and/or distribute this software for any purpose",
    "Unicode-3.0": "unicode license v3",
}


def _distribution_name(dist_info: Path) -> str:
    # "PyQt5-5.15.11.dist-info" becomes "PyQt5"
    return dist_info.name.removesuffix(".dist-info").rsplit("-", 1)[0]


def _licence_files(dist_info: Path) -> list[Path]:
    # PEP 639 wheels put licence files under dist-info/licenses/ rather than
    # at dist-info's own top level; numpy and Pillow both do this now. The
    # walk from dist-info reaches licenses/ too.
    return sorted(
        path
        for path in dist_info.rglob("*")
        if path.is_file() and _LICENCE_FILE_RE.match(path.name)
    )


def _licence_destination(name: str, dist_info: Path, source: Path) -> str:
    """`<name>-<path>`, the path relative to dist-info/licenses/ (or to
    dist-info) with `/` flattened to `_`, so numpy's many `LICENSE.txt` files
    under licenses/numpy/... each keep a name of their own."""
    licenses = dist_info / "licenses"
    base = licenses if source.is_relative_to(licenses) else dist_info
    return f"{name}-{'_'.join(source.relative_to(base).parts)}"


def _licence_from_metadata(dist_info: Path) -> str | None:
    """The `License:` line or licence classifier, when the wheel ships no text.

    Weaker than a real licence file and recorded as such, but naming the
    licence is better than saying nothing about a bundled dependency.
    """
    metadata = dist_info / "METADATA"
    if not metadata.is_file():
        return None
    for line in metadata.read_text(errors="replace").splitlines():
        if line.startswith("License:") and line.split(":", 1)[1].strip():
            return line
        if line.startswith("Classifier: License ::"):
            return line
    return None


def normalise_name(name: str) -> str:
    """As pip compares names: `PyQt5_Qt5` and `pyqt5-qt5` are one project."""
    return re.sub(r"[-_.]+", "-", name).lower()


_normalise = normalise_name


def _requirement(text: str) -> tuple[str, set[str]]:
    """A requirement's normalised name and the extras it asks for."""
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[([^\]]*)\])?", text)
    if match is None:
        return "", set()
    extras = {_normalise(e.strip()) for e in (match.group(2) or "").split(",") if e.strip()}
    return _normalise(match.group(1)), extras


def _requirement_lines(requirements: Path) -> list[str]:
    lines: list[str] = []
    for raw in requirements.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith(("-r ", "--requirement ")):
            lines += _requirement_lines(requirements.parent / line.split(None, 1)[1])
        elif line and not line.startswith("-"):
            lines.append(line)
    return lines


def requirement_closure(site_packages: Path, requirements: Path) -> set[str]:
    """Normalised names of `requirements` and everything installed they
    require. A `Requires-Dist` conditional on an extra counts only when a
    requirement asked for that extra; other markers are not evaluated."""
    by_name = {_normalise(_distribution_name(d)): d for d in site_packages.glob("*.dist-info")}
    pending = [_requirement(line) for line in _requirement_lines(requirements)]
    found: set[str] = set()
    walked: set[tuple[str, frozenset[str]]] = set()
    while pending:
        name, extras = pending.pop()
        if not name or (name, frozenset(extras)) in walked:
            continue
        walked.add((name, frozenset(extras)))
        found.add(name)
        metadata = by_name.get(name, Path()) / "METADATA"
        if not metadata.is_file():
            continue
        for line in metadata.read_text(errors="replace").splitlines():
            if not line.startswith("Requires-Dist:"):
                continue
            requirement, _, marker = line.split(":", 1)[1].partition(";")
            wanted = re.findall(r"extra\s*==\s*['\"]([^'\"]+)['\"]", marker)
            if wanted and not extras & {_normalise(w) for w in wanted}:
                continue
            pending.append(_requirement(requirement))
    return found


def dev_only_distributions(site_packages: Path, root: Path = ROOT) -> set[str]:
    """What `requirements-dev.txt` pulls in and `requirements.txt` does not.

    The venv a build runs from also holds the dev tools, and ruff's own SBOM
    names unpublished crates no notice could be fetched for, so these are
    exempt from the crate check. Exempting a named dev set rather than
    checking a named runtime set fails closed: a package the bundle gains
    some other way (a hook, a hidden import) is checked by default."""
    dev = root / "requirements-dev.txt"
    if not dev.is_file():
        return set()
    return requirement_closure(site_packages, dev) - requirement_closure(
        site_packages, root / "requirements.txt"
    )


def sbom_crates(dist_info: Path) -> list[dict[str, str]]:
    """The crates.io crates a wheel's CycloneDX SBOMs list as required, as
    name/version/licence/sha256. Some are compile-time only (proc macros), and
    shipping their notices too is harmless. Build-script dependencies
    (`scope: excluded`, such as pyo3-build-config) are left out: in this SBOM
    none of them generates code that is compiled in."""
    crates: dict[tuple[str, str], dict[str, str]] = {}
    for sbom in sorted((dist_info / "sboms").glob("*.json")):
        document = json.loads(sbom.read_text())
        if document.get("bomFormat") != "CycloneDX":
            continue
        for component in document.get("components", []):
            if not component.get("purl", "").startswith("pkg:cargo/"):
                continue
            if component.get("scope") == "excluded":
                continue
            licences = [
                entry.get("expression") or entry.get("license", {}).get("id", "")
                for entry in component.get("licenses", [])
            ]
            hashes = {h.get("alg"): h.get("content") for h in component.get("hashes", [])}
            key = (component["name"], component["version"])
            crates[key] = {
                "name": key[0],
                "version": key[1],
                "licence": " AND ".join(e for e in licences if e) or "unstated",
                "sha256": hashes.get("SHA-256", ""),
            }
    return [crates[key] for key in sorted(crates)]


def crate_notices_path(dist_info: Path, notices_dir: Path) -> Path:
    return notices_dir / f"{dist_info.name.removesuffix('.dist-info')}-crates.txt"


def wheel_supplement_dir(dist_info: Path, notices_dir: Path) -> Path:
    """Under `wheels/` so a crate and a wheel of one name never share a
    directory. Named from the normalised name, `_`-joined, and the version, so
    the Windows wheel's `PyQt5_Qt5-5.15.2.dist-info` and Linux's lowercase
    `pyqt5_qt5-5.15.19.dist-info` land in directories named alike."""
    name, version = dist_info.name.removesuffix(".dist-info").rsplit("-", 1)
    directory = f"{_normalise(name).replace('-', '_')}-{version}"
    return notices_dir / "supplements" / "wheels" / directory


def required_supplements(name: str, directory: Path) -> tuple[str, ...]:
    """The files `directory` must hold for wheel `name`: ICU's text only when
    the notices file's `Repositories:` line names `icu` (no Windows wheel ships
    ICU)."""
    required = KNOWN_SUPPLEMENTED[name]
    notices = directory / required[0]
    if name == "pyqt5-qt5" and notices.is_file():
        repositories = next(
            (
                line
                for line in notices.read_text("utf-8", errors="replace").splitlines()
                if line.startswith("Repositories: ")
            ),
            "",
        )
        if not re.search(r"(?:^|[ ,])icu(?: \(|,|$)", repositories.removeprefix("Repositories: ")):
            return tuple(f for f in required if not f.startswith("ICU-"))
    return required


def _uncovered_crates(dist_info: Path, notices_dir: Path) -> list[str]:
    """Linked crates the checked-in notices file has no entry for: all of
    them when the file is absent."""
    crates = sbom_crates(dist_info)
    path = crate_notices_path(dist_info, notices_dir)
    covered = (
        {(m[0], m[1]) for m in _CRATE_HEADER_RE.findall(path.read_text())}
        if path.is_file()
        else set()
    )
    return [
        f"{c['name']} {c['version']}" for c in crates if (c["name"], c["version"]) not in covered
    ]


def _crate_linking(site_packages: Path, exempt: set[str] | frozenset[str]) -> list[Path]:
    """The dist-info directories whose crates need notices: every
    SBOM-carrying wheel not in `exempt`."""
    return [
        d
        for d in sorted(site_packages.glob("*.dist-info"))
        if _normalise(_distribution_name(d)) not in exempt and sbom_crates(d)
    ]


def _collection(
    site_packages: Path,
    notices_dir: Path,
    exempt: set[str] | frozenset[str],
    must_link: frozenset[str],
) -> tuple[dict[str, bytes], list[str]]:
    """What `collect` would write, as destination name to bytes, and its
    gaps. Two different texts landing on one name is a gap, so a collision is
    loud rather than one text silently replacing another; an identical copy
    is simply dropped."""
    files: dict[str, bytes] = {}
    gaps: list[str] = []

    def add(destination: str, data: bytes) -> None:
        if files.get(destination, data) != data:
            gaps.append(f"two different licence texts would both be written as {destination}")
        files.setdefault(destination, data)

    linking = _crate_linking(site_packages, exempt)
    for dist_info in sorted(site_packages.glob("*.dist-info")):
        name = _distribution_name(dist_info)
        if dist_info in linking:
            notices = crate_notices_path(dist_info, notices_dir)
            uncovered = _uncovered_crates(dist_info, notices_dir)
            if uncovered:
                gaps.append(
                    f"{name} links {len(uncovered)} crates not in {notices.name}, first "
                    f"{uncovered[0]}; rerun with --regenerate-crate-notices"
                )
            else:
                add(notices.name, notices.read_bytes())
        elif _normalise(name) in must_link:
            gaps.append(
                f"{name} links Rust crates but its wheel carries no CycloneDX SBOM "
                "naming them, so their notices cannot be checked"
            )
        if _normalise(name) in KNOWN_SUPPLEMENTED:
            supplement = wheel_supplement_dir(dist_info, notices_dir)
            required = required_supplements(_normalise(name), supplement)
            missing = [f for f in required if not (supplement / f).is_file()]
            if missing:
                version = dist_info.name.removesuffix(".dist-info").rsplit("-", 1)[1]
                gaps.append(
                    f"{name} {version} ships third-party code its wheel has no notices for, and "
                    f"packaging/notices/supplements/wheels/ lacks {', '.join(missing)} for this "
                    "version; run tools/qt_notices.py --regenerate and review the diff"
                )
            else:
                # Named from the normalised name, as the Qt check looks them up,
                # so the Windows wheel's capitalised dist-info is found by name,
                # not only because NTFS ignores case.
                stem = _normalise(name).replace("-", "_")
                for file_name in required:
                    add(f"{stem}-{file_name}", (supplement / file_name).read_bytes())
        texts = _licence_files(dist_info)
        if texts:
            for source in texts:
                add(_licence_destination(name, dist_info, source), source.read_bytes())
            continue
        classifier = _licence_from_metadata(dist_info)
        if classifier is None:
            gaps.append(f"{name} has no licence text or classifier")
        else:
            add(f"{name}-LICENSE.txt", (classifier + "\n").encode())
    return files, gaps


def collect(
    site_packages: Path,
    out_dir: Path,
    notices_dir: Path = NOTICES_DIR,
    exempt: set[str] | frozenset[str] = frozenset(),
    must_link: frozenset[str] = KNOWN_CRATE_LINKING,
) -> list[str]:
    """Copy every licence text into `out_dir`, returning one sentence per
    gap; a caller shipping a bundle must treat any gap as fatal."""
    files, gaps = _collection(site_packages, notices_dir, exempt, must_link)
    _write(files, out_dir)
    return gaps


def _write(files: dict[str, bytes], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for destination, data in files.items():
        (out_dir / destination).write_bytes(data)


def extract_comment_block(source: str, first: str, last: str) -> tuple[str | None, str]:
    """The comment block of `source` from the line holding `first` to the one
    holding `last`, with the comment markers removed, or `None` and why."""
    lines = source.splitlines()
    start = next((i for i, line in enumerate(lines) if first in line), None)
    if start is None:
        return None, f"no line holds {first!r}"
    end = next((i for i in range(start, len(lines)) if last in lines[i]), None)
    if end is None:
        return None, f"no line after {first!r} holds {last!r}"
    block: list[str] = []
    for line in lines[start : end + 1]:
        stripped = line.strip()
        if not stripped.startswith("#"):
            return None, f"the block from {first!r} is broken by a line that is not a comment"
        block.append(stripped[1:].removeprefix(" "))
    text = "\n".join(block)
    if "copyright" not in block[0].lower():
        return None, f"its first line {block[0]!r} is not a copyright line"
    if _MIT_PERMISSION not in " ".join(text.lower().split()):
        return None, "it lacks the MIT permission sentence"
    return text, ""


def in_source_notices(root: Path = ROOT) -> tuple[bytes | None, list[str]]:
    """The text of `IN_SOURCE_NOTICES_NAME`, and a gap for each block that
    cannot be extracted whole."""
    parts = [
        "Third-party notices carried in daubED's own source code, as comments,",
        "beside the work adapted from each project. Copied out here because a",
        "built program does not keep its source comments.",
        "",
    ]
    gaps: list[str] = []
    for relative, covers, first, last in IN_SOURCE_NOTICES:
        path = root / relative
        if not path.is_file():
            gaps.append(f"{relative} is listed in IN_SOURCE_NOTICES but does not exist")
            continue
        text, why = extract_comment_block(path.read_text("utf-8"), first, last)
        if text is None:
            gaps.append(f"the notice in {relative} cannot be extracted: {why}")
            continue
        parts += [f"==== {covers} ({relative}) ====", "", text, ""]
    return (None if gaps else "\n".join(parts).encode()), gaps


def _bundle_collection(site_packages: Path, root: Path) -> tuple[dict[str, bytes], list[str]]:
    # The one path a frozen build, the CLI and the verifier share, so they
    # cannot disagree on what a bundle holds: dev-only wheels exempt.
    exempt = dev_only_distributions(site_packages, root)
    files, gaps = _collection(site_packages, NOTICES_DIR, exempt, KNOWN_CRATE_LINKING)
    # Always this checkout's sources: `root` only relocates the requirement files.
    notices, notice_gaps = in_source_notices(ROOT)
    if notices is not None:
        files[IN_SOURCE_NOTICES_NAME] = notices
    return files, gaps + notice_gaps


def bundle_gaps(site_packages: Path, root: Path = ROOT) -> list[str]:
    """`collect_for_bundle`'s gaps without writing anything, so a build can
    stop before spending minutes on analysis."""
    return _bundle_collection(site_packages, root)[1]


def collect_for_bundle(site_packages: Path, out_dir: Path, root: Path = ROOT) -> list[str]:
    """Write a frozen build's licence texts, returning its gaps. The
    PyInstaller spec and the CLI both go through here."""
    files, gaps = _bundle_collection(site_packages, root)
    _write(files, out_dir)
    return gaps


def expected_files(site_packages: Path, root: Path = ROOT) -> set[str]:
    """The file names `collect_for_bundle` writes, for checking a bundle.
    Only meaningful alongside `bundle_gaps`: a gap removes its file."""
    return set(_bundle_collection(site_packages, root)[0])


def _fetch_crate(crate: dict[str, str]) -> bytes:
    url = _CRATE_URL.format(name=crate["name"], version=crate["version"])
    if not crate["sha256"]:
        raise ValueError(f"{url}: the SBOM gives no SHA-256 to check the download against")
    request = urllib.request.Request(url, headers={"User-Agent": "daubED-collect-licenses"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != crate["sha256"]:
        raise ValueError(f"{url}: SHA-256 {digest} does not match the SBOM's {crate['sha256']}")
    return data


def _supplements(notices_dir: Path, name: str, version: str) -> list[tuple[str, bytes]]:
    directory = notices_dir / "supplements" / f"{name}-{version}"
    if not directory.is_dir():
        return []
    return [
        (f"{path.name} (supplied, not in the crates.io archive)", path.read_bytes())
        for path in sorted(directory.iterdir())
        if path.is_file()
    ]


def _flat(data: bytes) -> str:
    return " ".join(data.decode("utf-8", errors="replace").lower().split())


def unmet_licences(licence: str, files: list[tuple[str, bytes]]) -> list[str]:
    """The parts of an SPDX expression no file carries the full text for.

    Each `AND` term needs one of its `OR` choices present in full; a pointer
    such as "licensed under MIT or Apache-2.0" carries neither. An id with no
    known marker can never be met, so it fails closed until one is added."""
    texts = [_flat(data) for _, data in files]
    unmet: list[str] = []
    for term in re.split(r"\s+AND\s+", licence.replace("(", "").replace(")", "")):
        choices = [c.split(" WITH ")[0].strip() for c in re.split(r"\s+OR\s+", term)]
        if not any(
            c in _FULL_TEXT_MARKERS and any(_FULL_TEXT_MARKERS[c] in t for t in texts)
            for c in choices
        ):
            unmet.append(term.strip())
    return unmet


def crate_notice_files(archive: bytes, name: str, version: str) -> list[tuple[str, bytes]]:
    """A `.crate` archive's notice files, from its root and a top-level
    `LICENSES/` directory, as (path within the crate, bytes), sorted by path."""
    root = f"{name}-{version}/"
    found: list[tuple[str, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.startswith(root):
                continue
            inner = member.name[len(root) :]
            parts = inner.split("/")
            if (
                len(parts) == 1
                and _CRATE_NOTICE_RE.match(parts[0])
                or (len(parts) == 2 and parts[0].upper() == "LICENSES")
            ):
                extracted = tar.extractfile(member)
                if extracted is not None:
                    found.append((inner, extracted.read()))
    return sorted(found)


def render_crate_notices(
    dist_name: str, entries: list[tuple[dict[str, str], list[tuple[str, bytes]]]]
) -> str:
    """The notices file: one `==== name version (licence) ====` block per
    crate, a text repeated byte for byte from an earlier crate given as a
    pointer to it rather than again."""
    lines = [
        f"Notices for the Rust crates linked into {dist_name}'s native extension,",
        "as listed by the CycloneDX SBOM its wheel ships. Each text below is a",
        "file from that crate's crates.io release archive, trailing whitespace",
        "trimmed, or one marked supplied: the crate's own licence text from its",
        "upstream repository where the archive carries only a pointer to it.",
        "A text identical to an earlier crate's points to it instead.",
        "Generated by tools/collect_licenses.py --regenerate-crate-notices.",
        "",
    ]
    seen: dict[bytes, str] = {}
    for crate, files in entries:
        lines += [f"==== {crate['name']} {crate['version']} ({crate['licence']}) ====", ""]
        for inner, data in files:
            label = f"{crate['name']} {crate['version']} {inner}"
            if data in seen:
                lines += [f"---- {inner}: identical to {seen[data]} above ----", ""]
                continue
            seen[data] = label
            lines += [f"---- {inner} ----", data.decode("utf-8", errors="replace").rstrip(), ""]
    return "\n".join(lines) + "\n"


def regenerate_crate_notices(
    site_packages: Path, notices_dir: Path, exempt: set[str] | frozenset[str]
) -> int:
    """Fetch every linked crate's notice files and rewrite each SBOM-carrying
    wheel's notices file. Writes nothing for a wheel with a crate whose files
    lack the full text of its licence, since an entry without it would
    satisfy the check without meeting the obligation it stands for: such a
    crate needs a file under `<notices_dir>/supplements/<name>-<version>/`."""
    status = 0
    for dist_info in _crate_linking(site_packages, exempt):
        crates = sbom_crates(dist_info)
        entries = []
        bare: list[str] = []
        for crate in crates:
            name, version = crate["name"], crate["version"]
            files = crate_notice_files(_fetch_crate(crate), name, version)
            files += _supplements(notices_dir, name, version)
            unmet = unmet_licences(crate["licence"], files)
            if unmet:
                bare.append(f"{name} {version} (no full text for {' AND '.join(unmet)})")
            entries.append((crate, files))
        dist_name = _distribution_name(dist_info)
        if bare:
            print(f"collect_licenses: {dist_name}: " + "; ".join(bare))
            status = 1
            continue
        path = crate_notices_path(dist_info, notices_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(path.name + ".tmp")
        staged.write_text(render_crate_notices(dist_name, entries))
        os.replace(staged, path)
        print(f"collect_licenses: wrote {len(entries)} crates' notices to {path}")
    return status


def cpython_incorporated_section(license_rst: str, version: str) -> str:
    """The incorporated-software section of CPython's `Doc/license.rst`, with
    a header saying where it came from. Raises when the heading is missing,
    which is what a restructured document looks like."""
    lines = license_rst.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == _CPYTHON_SECTION), None)
    if start is None:
        raise ValueError(f"Doc/license.rst at v{version} has no {_CPYTHON_SECTION!r} section")
    header = [
        f"Notices for software incorporated in CPython {version}, which this bundle's",
        "Python runtime (its shared library and the standard library's extension modules)",
        "is built from. This is the section of that name from CPython's",
        f"Doc/license.rst at tag v{version}, github.com/python/cpython.",
        "Generated by tools/collect_licenses.py --regenerate-cpython-notices.",
        "",
    ]
    return "\n".join(header + lines[start:]).rstrip() + "\n"


def regenerate_cpython_notices(version: str, out_dir: Path = RUNTIME_CPYTHON_DIR) -> int:
    if not re.fullmatch(r"3\.[0-9]+\.[0-9]+", version):
        print(f"collect_licenses: {version!r} is not a CPython release number like 3.11.9")
        return 2
    url = _CPYTHON_LICENSE_URL.format(version=version)
    request = urllib.request.Request(url, headers={"User-Agent": "daubED-collect-licenses"})
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode("utf-8")
    try:
        section = cpython_incorporated_section(text, version)
    except ValueError as error:
        print(f"collect_licenses: {error}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cpython-{version}-incorporated-software.txt"
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(section, encoding="utf-8", newline="\n")
    os.replace(staged, path)
    print(f"collect_licenses: wrote {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site-packages", type=Path, default=None)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 if any package has neither licence text nor a classifier, "
        "or links a crate the checked-in notices do not cover",
    )
    parser.add_argument(
        "--regenerate-crate-notices",
        action="store_true",
        help=f"fetch linked crates' notices from crates.io into {NOTICES_DIR.relative_to(ROOT)}",
    )
    parser.add_argument(
        "--regenerate-cpython-notices",
        metavar="X.Y.Z",
        help="fetch CPython X.Y.Z's incorporated-software notices into "
        f"{RUNTIME_CPYTHON_DIR.relative_to(ROOT)}",
    )
    args = parser.parse_args()
    if args.regenerate_cpython_notices:
        return regenerate_cpython_notices(args.regenerate_cpython_notices)
    if args.out is None and not args.regenerate_crate_notices:
        parser.error("--out is required")

    site_packages = args.site_packages
    if site_packages is None:
        # The checked-out venv if there is one, otherwise whatever interpreter
        # is running this, so the script still works where no .venv exists.
        site_packages = (
            DEFAULT_SITE_PACKAGES
            if DEFAULT_SITE_PACKAGES.is_dir()
            else Path(sysconfig.get_paths()["purelib"])
        )
    if not site_packages.is_dir():
        print(f"collect_licenses: no such site-packages directory: {site_packages}")
        return 2
    if args.regenerate_crate_notices:
        exempt = dev_only_distributions(site_packages)
        return regenerate_crate_notices(site_packages, NOTICES_DIR, exempt)

    gaps = collect_for_bundle(site_packages, args.out)
    for gap in gaps:
        print(f"collect_licenses: {gap}")
    if gaps and args.strict:
        return 1
    print(f"collect_licenses: wrote licence texts to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
