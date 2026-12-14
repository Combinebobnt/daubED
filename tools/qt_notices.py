#!/usr/bin/env python3
"""Notices for the third-party code inside the PyQt5-Qt5 wheel's binaries:
ICU, and the components Qt compiles into its own libraries and plugins.

**The wheel's own licence file is Qt's LGPL-3 text and nothing else**, yet it
ships ICU 56 as three shared libraries, and Qt's libraries carry code such as
pcre2, double-conversion, harfbuzz-ng, md4c, libjpeg, libtiff and libwebp
built in. A bundle copying those binaries has to carry their notices too.

**The texts come from Qt's own attribution files, at the wheel's exact tag.**
Every Qt repository records each bundled component in a `qt_attribution.json`
naming its licence file, and GitHub's `qt/<repo>` mirrors carry the tag
`v<version>-lts-lgpl`. Every attribution entry of every repository a bundled
binary comes from ships, Windows, macOS and Android ones included: choosing
per component needs a judgement of what each binary compiled in, and the
obvious probe gets it wrong (QtCore builds its CBOR classes on tinycbor, whose
own function names appear nowhere in the library's strings).

**The result is checked in, keyed by the wheel's version**, under
`packaging/notices/supplements/wheels/<dist-info stem>/`, and the build only
reads it. `tools/collect_licenses.py` treats a PyQt5-Qt5 wheel with no
directory for its version as a gap, so an upgraded wheel stops the build until
this is rerun and its diff reviewed:

    .venv/bin/python3 tools/qt_notices.py --regenerate

Regenerating refuses a wheel whose QtCore or ICU library does not embed the
version the sources are fetched for. An entry naming licence files is taken
as met by them, even where one is only a pointer; an entry naming none must
be public domain or have its licence's full text somewhere in the file, and is
refused otherwise. Such a text goes under the version directory's `extra/`,
which is read as input and never shipped itself.

**The attribution files are not strict JSON**: about half hold raw newlines
inside strings, so they are parsed with `strict=False`.

`QT_BINARY_REPOS` names every bundled Qt binary and the repository it is
built from. A bundled binary outside it, or from a repository the checked-in
file does not cover, is a gap at build time and in both bundle verifiers: a
new `import PyQt5.QtSql` pulls in code the version key alone cannot see.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import sys
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.collect_licenses import (  # noqa: E402
    DEFAULT_SITE_PACKAGES,
    NOTICES_DIR,
    unmet_licences,
    wheel_supplement_dir,
)

QT_TAG = "v{version}-lts-lgpl"
ICU_TAG = "release-56-1"
ICU_VERSION = "56.1"
ICU_LICENCE_PATH = "icu4c/license.html"
SUPPLEMENT_NAME = "QT-THIRD-PARTY.txt"
ICU_NAME = f"ICU-{ICU_VERSION}-license.html"
#: The collector names a wheel's files after its dist-info stem's name part.
DIST_NAME = "pyqt5_qt5"
BUNDLED_SUPPLEMENT = f"{DIST_NAME}-{SUPPLEMENT_NAME}"
BUNDLED_ICU = f"{DIST_NAME}-{ICU_NAME}"
#: Always bundled with PyQt5, so its absence means the check looks in the wrong place.
QT_ANCHOR = "lib/libQt5Core.so.5"
#: Not a Qt repository: ICU's text is fetched from unicode-org, and `icu`
#: appears on the Repositories line only because its file is written beside.
ICU_REPO = "icu"
EXTRA_DIR = "extra"

_TREE_URL = "https://api.github.com/repos/{org}/{repo}/git/trees/{tag}?recursive=1"
_RAW_URL = "https://raw.githubusercontent.com/{org}/{repo}/{tag}/{path}"
_REPOSITORIES_PREFIX = "Repositories: "

#: Every Qt binary a frozen build bundles, relative to `PyQt5/Qt5/`, and the
#: repository it is built from (checked against each repository's source
#: tree at the tag). Exact names, so a new plugin in a known directory is
#: reviewed rather than assumed.
QT_BINARY_REPOS: dict[str, str] = {
    "lib/libicudata.so.56": ICU_REPO,
    "lib/libicui18n.so.56": ICU_REPO,
    "lib/libicuuc.so.56": ICU_REPO,
    "lib/libQt5Core.so.5": "qtbase",
    "lib/libQt5DBus.so.5": "qtbase",
    "lib/libQt5EglFSDeviceIntegration.so.5": "qtbase",
    "lib/libQt5Gui.so.5": "qtbase",
    "lib/libQt5Network.so.5": "qtbase",
    "lib/libQt5Widgets.so.5": "qtbase",
    "lib/libQt5XcbQpa.so.5": "qtbase",
    "plugins/generic/libqevdevkeyboardplugin.so": "qtbase",
    "plugins/generic/libqevdevmouseplugin.so": "qtbase",
    "plugins/generic/libqevdevtabletplugin.so": "qtbase",
    "plugins/generic/libqevdevtouchplugin.so": "qtbase",
    "plugins/generic/libqtuiotouchplugin.so": "qtbase",
    "plugins/imageformats/libqgif.so": "qtbase",
    "plugins/imageformats/libqico.so": "qtbase",
    "plugins/imageformats/libqjpeg.so": "qtbase",
    "plugins/platforminputcontexts/libcomposeplatforminputcontextplugin.so": "qtbase",
    "plugins/platforminputcontexts/libibusplatforminputcontextplugin.so": "qtbase",
    "plugins/platforms/libqeglfs.so": "qtbase",
    "plugins/platforms/libqlinuxfb.so": "qtbase",
    "plugins/platforms/libqminimal.so": "qtbase",
    "plugins/platforms/libqminimalegl.so": "qtbase",
    "plugins/platforms/libqoffscreen.so": "qtbase",
    "plugins/platforms/libqvnc.so": "qtbase",
    "plugins/platforms/libqxcb.so": "qtbase",
    "plugins/platformthemes/libqxdgdesktopportal.so": "qtbase",
    "plugins/xcbglintegrations/libqxcb-egl-integration.so": "qtbase",
    "plugins/xcbglintegrations/libqxcb-glx-integration.so": "qtbase",
    "lib/libQt5Qml.so.5": "qtdeclarative",
    "lib/libQt5QmlModels.so.5": "qtdeclarative",
    "lib/libQt5Quick.so.5": "qtdeclarative",
    "lib/libQt5Svg.so.5": "qtsvg",
    "plugins/iconengines/libqsvgicon.so": "qtsvg",
    "plugins/imageformats/libqsvg.so": "qtsvg",
    "plugins/imageformats/libqicns.so": "qtimageformats",
    "plugins/imageformats/libqtga.so": "qtimageformats",
    "plugins/imageformats/libqtiff.so": "qtimageformats",
    "plugins/imageformats/libqwbmp.so": "qtimageformats",
    "plugins/imageformats/libqwebp.so": "qtimageformats",
    "lib/libQt5WaylandClient.so.5": "qtwayland",
    "plugins/platforms/libqwayland-egl.so": "qtwayland",
    "plugins/platforms/libqwayland-generic.so": "qtwayland",
    "plugins/platforms/libqwayland-xcomposite-egl.so": "qtwayland",
    "plugins/platforms/libqwayland-xcomposite-glx.so": "qtwayland",
    "plugins/wayland-decoration-client/libbradient.so": "qtwayland",
    "plugins/wayland-graphics-integration-client/libdmabuf-server.so": "qtwayland",
    "plugins/wayland-graphics-integration-client/libdrm-egl-server.so": "qtwayland",
    "plugins/wayland-graphics-integration-client/libqt-plugin-wayland-egl.so": "qtwayland",
    "plugins/wayland-graphics-integration-client/libshm-emulation-server.so": "qtwayland",
    "plugins/wayland-graphics-integration-client/libxcomposite-egl.so": "qtwayland",
    "plugins/wayland-graphics-integration-client/libxcomposite-glx.so": "qtwayland",
    "plugins/wayland-shell-integration/libfullscreen-shell-v1.so": "qtwayland",
    "plugins/wayland-shell-integration/libivi-shell.so": "qtwayland",
    "plugins/wayland-shell-integration/libwl-shell.so": "qtwayland",
    "plugins/wayland-shell-integration/libxdg-shell.so": "qtwayland",
    "plugins/wayland-shell-integration/libxdg-shell-v5.so": "qtwayland",
    "plugins/wayland-shell-integration/libxdg-shell-v6.so": "qtwayland",
    "lib/libQt5WebSockets.so.5": "qtwebsockets",
    "plugins/platforms/libqwebgl.so": "qtwebglplugin",
}

Fetch = Callable[[str], bytes]


class NoticeError(Exception):
    """Regenerating cannot produce a complete, matching notices file."""


@dataclass(frozen=True)
class Attribution:
    repo: str
    json_path: str
    entry: dict


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "daubED-qt-notices"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def attribution_paths(repo: str, tag: str, fetch: Fetch) -> list[str]:
    """Every `qt_attribution.json` in `qt/<repo>` at `tag`, sorted. Empty is a
    real answer: some repositories bundle no third-party code."""
    url = _TREE_URL.format(org="qt", repo=repo, tag=tag)
    listing = json.loads(fetch(url))
    if not isinstance(listing, dict) or "tree" not in listing:
        # A rate-limited reply is JSON holding only a message.
        message = listing.get("message") if isinstance(listing, dict) else listing
        raise NoticeError(f"{url} returned no tree: {message}")
    if listing.get("truncated"):
        raise NoticeError(f"{url} returned a truncated tree")
    return sorted(
        e["path"]
        for e in listing["tree"]
        if e.get("type") == "blob" and posixpath.basename(e["path"]) == "qt_attribution.json"
    )


def parse_attribution(data: bytes) -> list[dict]:
    parsed = json.loads(data.decode("utf-8"), strict=False)
    return parsed if isinstance(parsed, list) else [parsed]


def licence_paths(entry: dict, json_dir: str) -> list[str]:
    """The entry's licence files as repository paths, `../` resolved."""
    names = entry.get("LicenseFiles")
    if names is None:
        names = [entry["LicenseFile"]] if entry.get("LicenseFile") else []
    return [posixpath.normpath(posixpath.join(json_dir, name)) for name in names]


def _text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace").rstrip()


def _field(entry: dict, key: str) -> str:
    value = entry.get(key)
    if isinstance(value, list):
        value = "\n".join(str(v) for v in value)
    return "\n".join(line.rstrip() for line in str(value or "").strip().splitlines())


def render(
    version: str,
    repos: Iterable[str],
    attributions: list[Attribution],
    texts: dict[tuple[str, str], bytes],
    extra: list[tuple[str, bytes]] = (),
) -> str:
    """The notices file. `texts` maps (repo, path) to each licence file's
    bytes; `extra` is supplied texts for entries that name none of their
    own. Raises `NoticeError` for an entry naming no licence file that is
    neither public domain nor met by a full text; an entry naming files is
    not checked further."""
    repos = sorted(repos)
    with_entries = {a.repo for a in attributions}
    listed = []
    for repo in repos:
        if repo == ICU_REPO:
            listed.append(f"{repo} (ICU {ICU_VERSION}, in {ICU_NAME})")
        elif repo not in with_entries:
            listed.append(f"{repo} (no third-party code)")
        else:
            listed.append(repo)

    every_text = [(f"{r}/{p}", d) for (r, p), d in sorted(texts.items())] + list(extra)
    refused: list[str] = []
    blocks: list[str] = []
    seen: dict[bytes, str] = {}
    for item in attributions:
        entry = item.entry
        json_dir = posixpath.dirname(item.json_path)
        name = entry.get("Name") or entry.get("Id") or "unnamed"
        label = f"{name} ({entry.get('Id', '')}) [{item.repo}/{json_dir}]"
        lines = [f"==== {label} ===="]
        for key in ("License", "Version", "Copyright", "QtUsage"):
            value = _field(entry, key)
            if value:
                lines.append(f"{key}: {value}")
        lines.append("")
        paths = licence_paths(entry, json_dir)
        if paths:
            for path in paths:
                data = texts[(item.repo, path)]
                if data in seen:
                    lines += [f"---- {path}: identical to {seen[data]} above ----", ""]
                    continue
                seen[data] = f"{item.repo}/{path}"
                lines += [f"---- {path} ----", _text(data), ""]
        elif _field(entry, "License") == "Public Domain":
            lines += [
                "---- public domain: the Copyright line above is the whole statement ----",
                "",
            ]
        elif entry.get("LicenseId"):
            licence_id = str(entry["LicenseId"])
            unmet = unmet_licences(licence_id, every_text)
            if unmet:
                refused.append(f"{label}: no full text for {' AND '.join(unmet)}")
            lines += [
                f"---- no file of its own: the full {licence_id} text appears in this file ----",
                "",
            ]
        else:
            refused.append(f"{label}: no licence file, no LicenseId, and not public domain")
        blocks += lines
    if refused:
        raise NoticeError("; ".join(refused))

    header = [
        f"Notices for the third-party code built into the Qt {version} libraries and",
        "plugins this bundle carries from the PyQt5-Qt5 wheel. Each block below is one",
        "entry of a qt_attribution.json file from the named Qt repository",
        f"(github.com/qt/<repository>) at tag {QT_TAG.format(version=version)}, followed",
        "by the licence files it names, trailing whitespace trimmed. Every entry of",
        "each repository is listed, including ones for platforms other than Linux.",
        "A text identical to an earlier one points to it instead.",
        f"ICU's licence is in {ICU_NAME} beside this file, from unicode-org/icu",
        f"at tag {ICU_TAG}.",
        "Generated by tools/qt_notices.py --regenerate.",
        "",
        _REPOSITORIES_PREFIX + ", ".join(listed),
        "",
    ]
    tail: list[str] = []
    for name, data in extra:
        tail += [
            f"---- {EXTRA_DIR}/{name} (supplied, not in any Qt repository) ----",
            _text(data),
            "",
        ]
    return "\n".join(header + blocks + tail).rstrip() + "\n"


def covered_repos(text: str) -> set[str]:
    """The repositories a notices file's `Repositories:` line names."""
    for line in text.splitlines():
        if line.startswith(_REPOSITORIES_PREFIX):
            # Notes in parentheses may hold commas of their own.
            names = re.sub(r"\s*\([^)]*\)", "", line[len(_REPOSITORIES_PREFIX) :])
            return {part.strip() for part in names.split(",") if part.strip()}
    return set()


def qt_binary_gaps(names: Iterable[str], covered: set[str]) -> list[str]:
    """A sentence for each bundled Qt binary (relative to `PyQt5/Qt5/`) that
    `QT_BINARY_REPOS` does not map, or whose repository `covered` lacks.
    No QtCore among `names` is a gap too: the check is looking in the wrong place."""
    names = set(names)
    gaps: list[str] = []
    if QT_ANCHOR not in names:
        gaps.append(
            f"no PyQt5/Qt5/{QT_ANCHOR} among the bundled files, so the Qt licence check"
            " cannot see where this build puts Qt"
        )
    for name in sorted(names):
        repo = QT_BINARY_REPOS.get(name)
        if repo is None:
            gaps.append(
                f"PyQt5/Qt5/{name} is bundled but tools/qt_notices.py does not say which"
                " Qt repository it comes from; add it to QT_BINARY_REPOS and rerun --regenerate"
            )
        elif repo not in covered:
            gaps.append(
                f"PyQt5/Qt5/{name} comes from {repo}, which the Qt notices do not cover;"
                " rerun tools/qt_notices.py --regenerate"
            )
    return gaps


def _is_shared_object(name: str) -> bool:
    return name.endswith(".so") or ".so." in name


def bundled_qt_binaries(contents: Path) -> list[str]:
    """Regular shared objects under a bundle's `PyQt5/Qt5/`, relative to it.
    Symlinks are skipped: they point at a file listed in its own right."""
    root = contents / "PyQt5" / "Qt5"
    found: list[str] = []
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            if _is_shared_object(name) and not path.is_symlink() and path.is_file():
                found.append(path.relative_to(root).as_posix())
    return sorted(found)


def qt_toc_names(binaries: Iterable[tuple]) -> list[str]:
    """The Qt shared objects in a PyInstaller TOC, relative to `PyQt5/Qt5/`.
    The bundle-root SYMLINK entries are left out, as on disk."""
    prefix = "PyQt5/Qt5/"
    names: list[str] = []
    for dest, _, typecode in binaries:
        dest = Path(dest).as_posix()
        if typecode != "SYMLINK" and dest.startswith(prefix) and _is_shared_object(dest):
            names.append(dest[len(prefix) :])
    return sorted(names)


def _qt_dist_info(site_packages: Path) -> Path | None:
    found = sorted(site_packages.glob(f"{DIST_NAME}-*.dist-info"))
    if len(found) > 1:
        raise NoticeError(
            f"{len(found)} {DIST_NAME} dist-info directories in {site_packages}: "
            + ", ".join(p.name for p in found)
        )
    return found[0] if found else None


def _covered(directory: Path, notices: str, icu: str) -> tuple[set[str], list[str]]:
    """The repositories a directory's notices cover, ICU only when its file is
    there too, and what is missing."""
    path = directory / notices
    if not path.is_file():
        return set(), [f"{directory} lacks {notices}"]
    covered = covered_repos(path.read_text(encoding="utf-8", errors="replace"))
    if ICU_REPO in covered and not (directory / icu).is_file():
        covered.discard(ICU_REPO)
        return covered, [f"{directory} lacks {icu}"]
    return covered, []


def checked_in_repos(site_packages: Path, notices_dir: Path = NOTICES_DIR) -> set[str]:
    """What the checked-in notices for the installed wheel cover: nothing when
    there is no wheel or no file for its version."""
    dist_info = _qt_dist_info(site_packages)
    if dist_info is None:
        return set()
    directory = wheel_supplement_dir(dist_info, notices_dir)
    return _covered(directory, SUPPLEMENT_NAME, ICU_NAME)[0]


def qt_notice_errors(contents: Path) -> list[str]:
    """What a finished bundle's contents directory lacks for its Qt binaries,
    read from the bundle's own copy of the notices, so a stale build fails."""
    covered, errors = _covered(contents / "third-party", BUNDLED_SUPPLEMENT, BUNDLED_ICU)
    return errors + qt_binary_gaps(bundled_qt_binaries(contents), covered)


def _embeds(path: Path, pattern: bytes) -> bool:
    return path.is_file() and re.search(pattern, path.read_bytes()) is not None


def _write_atomically(path: Path, data: bytes) -> None:
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_bytes(data)
    os.replace(staged, path)


def regenerate(site_packages: Path, notices_dir: Path, fetch: Fetch = fetch) -> int:
    """Fetch every covered repository's attribution entries and their licence
    files, and ICU's licence, into the installed wheel's version directory.
    Writes nothing, and returns 1, on any mismatch or refusal."""
    try:
        dist_info = _qt_dist_info(site_packages)
    except NoticeError as error:
        print(f"qt_notices: {error}")
        return 1
    if dist_info is None:
        print(f"qt_notices: no {DIST_NAME} wheel in {site_packages}")
        return 1
    version = dist_info.name.removesuffix(".dist-info").rsplit("-", 1)[1]
    lib = site_packages / "PyQt5" / "Qt5" / "lib"
    if not _embeds(lib / "libQt5Core.so.5", re.escape(f"Qt {version} (".encode())):
        print(f"qt_notices: {lib / 'libQt5Core.so.5'} does not embed Qt {version}")
        return 1
    icu_version = re.escape(ICU_VERSION.encode())
    if not _embeds(lib / "libicuuc.so.56", rb"(?<![0-9.])" + icu_version + rb"(?![0-9])"):
        print(f"qt_notices: {lib / 'libicuuc.so.56'} does not embed ICU {ICU_VERSION}")
        return 1

    directory = wheel_supplement_dir(dist_info, notices_dir)
    extra_dir = directory / EXTRA_DIR
    extra = (
        [(p.name, p.read_bytes()) for p in sorted(extra_dir.iterdir()) if p.is_file()]
        if extra_dir.is_dir()
        else []
    )
    tag = QT_TAG.format(version=version)
    repos = sorted(set(QT_BINARY_REPOS.values()))
    attributions: list[Attribution] = []
    texts: dict[tuple[str, str], bytes] = {}
    try:
        for repo in repos:
            if repo == ICU_REPO:
                continue
            for json_path in attribution_paths(repo, tag, fetch):
                url = _RAW_URL.format(org="qt", repo=repo, tag=tag, path=json_path)
                for entry in parse_attribution(fetch(url)):
                    attributions.append(Attribution(repo, json_path, entry))
                    for path in licence_paths(entry, posixpath.dirname(json_path)):
                        if (repo, path) not in texts:
                            raw = _RAW_URL.format(org="qt", repo=repo, tag=tag, path=path)
                            texts[(repo, path)] = fetch(raw)
        notices = render(version, repos, attributions, texts, extra)
    except NoticeError as error:
        print(f"qt_notices: {error}")
        return 1
    icu = fetch(_RAW_URL.format(org="unicode-org", repo="icu", tag=ICU_TAG, path=ICU_LICENCE_PATH))

    directory.mkdir(parents=True, exist_ok=True)
    _write_atomically(directory / SUPPLEMENT_NAME, notices.encode())
    _write_atomically(directory / ICU_NAME, icu)
    print(
        f"qt_notices: wrote {len(attributions)} attribution entries from"
        f" {len(repos) - 1} repositories and {len(texts)} licence files to"
        f" {directory / SUPPLEMENT_NAME}, and {directory / ICU_NAME}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="fetch the installed wheel's Qt and ICU notices into "
        "packaging/notices/supplements/wheels/",
    )
    parser.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PACKAGES)
    args = parser.parse_args()
    if not args.regenerate:
        parser.error("nothing to do: pass --regenerate")
    return regenerate(args.site_packages, NOTICES_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
