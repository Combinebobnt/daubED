"""The host libraries a Linux frozen build deliberately does not bundle, so the
target system's own copies load instead.

**The bundle's glibc floor is the newest glibc symbol version anything in it
imports**, and a library PyInstaller copies off the build host carries that
host's floor with it. On a Debian 12 (glibc 2.36) build host, `libstdc++.so.6`
(`arc4random`) and `libexpat.so.1` (`arc4random_buf`) import GLIBC_2.36, which
alone stops the build starting on Ubuntu 22.04 (glibc 2.35). Leaving them out
moves the floor to 2.35, set by `libpython3.11.so.1.0` (`hypot`), which is
needed and cannot go. `libgcc_s.so.1` (GLIBC_2.35) goes too, though the floor
gains nothing from it: it is the same compiler runtime as `libstdc++`, and a
newer host `libstdc++` loaded beside the build host's older `libgcc_s` could
import a `GCC_` version that copy lacks.

**The host copies are safe to depend on** because what the bundle asks of them
is old: measured on the Debian 12 build, the highest C++ runtime versions any
bundled binary imports are GLIBCXX_3.4.21, CXXABI_1.3.9 and GCC_4.8.0 (GCC 5
era), and the expat API it uses dates from expat 2.1. Every glibc 2.35 system
ships newer of all three. `packaging/build_appimage.sh` prints those maxima on
every build, so a dependency that starts needing more shows up there.

**On Windows the left-out files are Qt's OpenGL fallbacks and the Universal
CRT**, for different reasons. PyInstaller's Qt hook always collects ANGLE
(`libEGL.dll`, `libGLESv2.dll`), its shader compiler (`d3dcompiler_47.dll`)
and Mesa's software renderer (`opengl32sw.dll`), plus the WebGL platform
plugin (`qwebgl.dll`). The official Qt 5.15.2 build is `-opengl dynamic`, so
those load only when something creates a GL context, and daubED creates none;
keeping them would ship about 25 MB and notices (Mesa and LLVM, Microsoft's
shader compiler) no Qt attribution file covers. The Universal CRT
(`ucrtbase.dll` and its `api-ms-win-*.dll` forwarders) is part of Windows 10
and later, so a copy PyInstaller picks up from the build machine is never the
one that should load.

**macOS leaves nothing out.** PyInstaller never collects a library from
`/usr/lib` or `/System`, so there is no host copy to drop.
"""

from __future__ import annotations

import fnmatch
import sys
from collections.abc import Iterable
from pathlib import Path, PurePath

#: Bundled-name of each library left to the host on Linux, matched exactly.
HOST_PROVIDED = ("libstdc++.so.6", "libgcc_s.so.1", "libexpat.so.1")

#: Per platform, the bundled file names left out of a frozen build. Linux
#: matches exactly; Windows matches case-insensitively, with shell patterns.
LEFT_OUT: dict[str, tuple[str, ...]] = {
    "linux": HOST_PROVIDED,
    "win32": (
        "libEGL.dll",
        "libGLESv2.dll",
        "d3dcompiler_47.dll",
        "opengl32sw.dll",
        "qwebgl.dll",
        "ucrtbase.dll",
        "api-ms-win-*.dll",
    ),
    "darwin": (),
}


def is_left_out(name: str, platform: str = sys.platform) -> bool:
    """True when a bundled file named `name` is one `platform` leaves out."""
    if platform not in LEFT_OUT:
        raise ValueError(f"no left-out list for platform {platform!r}")
    if platform == "win32":
        lowered = name.lower()
        return any(fnmatch.fnmatchcase(lowered, rule.lower()) for rule in LEFT_OUT[platform])
    return name in LEFT_OUT[platform]


def _file_name(dest: str) -> str:
    return PurePath(dest.replace("\\", "/")).name


def without_host_provided(toc: Iterable[tuple], platform: str = sys.platform) -> list[tuple]:
    """`toc`, a PyInstaller TOC of `(dest_name, src_name, typecode)` entries,
    minus every entry whose destination file `platform` leaves out. The spec
    filters `a.datas` as well as `a.binaries`: Analysis files a library's
    soname symlink under datas, so one pulled in by its full versioned name
    would bring its `HOST_PROVIDED` name back that way."""
    return [entry for entry in toc if not is_left_out(_file_name(entry[0]), platform)]


def bundled_host_provided(contents: Path, platform: str = sys.platform) -> list[str]:
    """Each left-out file found anywhere under a bundle's contents directory,
    relative to it and sorted; empty means the exclusion held."""
    return sorted(
        path.relative_to(contents).as_posix()
        for path in contents.rglob("*")
        if is_left_out(path.name, platform) and (path.is_symlink() or path.is_file())
    )
