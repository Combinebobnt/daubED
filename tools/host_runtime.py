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
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path, PurePath

#: Bundled-name of each library left to the host, matched exactly.
HOST_PROVIDED = ("libstdc++.so.6", "libgcc_s.so.1", "libexpat.so.1")


def without_host_provided(toc: Iterable[tuple]) -> list[tuple]:
    """`toc`, a PyInstaller TOC of `(dest_name, src_name, typecode)` entries,
    minus every entry whose destination file is in `HOST_PROVIDED`. The spec
    filters `a.datas` as well as `a.binaries`: Analysis files a library's
    soname symlink under datas, so one pulled in by its full versioned name
    would bring its `HOST_PROVIDED` name back that way."""
    return [entry for entry in toc if PurePath(entry[0]).name not in HOST_PROVIDED]


def bundled_host_provided(contents: Path) -> list[str]:
    """Each `HOST_PROVIDED` file found anywhere under a bundle's contents
    directory, relative to it and sorted; empty means the exclusion held."""
    return sorted(
        str(path.relative_to(contents))
        for path in contents.rglob("*")
        if path.name in HOST_PROVIDED and (path.is_symlink() or path.is_file())
    )
