"""Which bundled files are shared objects, per platform, by name alone.

The licence checks walk a bundle (or a PyInstaller TOC) for native code that
needs a notice. A predicate that only knew Linux's `.so` would find nothing in
a Windows bundle and so pass it silently, which is why the platform is an
argument rather than a guess: the checks are unit-tested on Linux against
Windows- and macOS-shaped trees.

**On macOS a name is not enough.** A framework's library has no suffix at all
(`QtCore.framework/Versions/5/QtCore`), which the path rule below catches, but
nothing stops a wheel shipping an extensionless library elsewhere. The walks
over a finished bundle therefore ask `bundled_shared_object`, which falls
back to reading the file's Mach-O header there.
"""

from __future__ import annotations

import sys
from pathlib import Path, PurePath

from tools.macho import is_macho


def _is_framework_binary(path: PurePath) -> bool:
    # <Name>.framework/Versions/<version>/<Name>
    parts = path.parts
    return len(parts) >= 4 and parts[-3] == "Versions" and parts[-4] == f"{parts[-1]}.framework"


def is_shared_object(relative_path: str, platform: str = sys.platform) -> bool:
    """True when `relative_path` names a native library or extension module on
    `platform`. Linux: `.so` or a versioned `.so.N`. Windows: `.dll` or `.pyd`,
    in any case, since NTFS names are case-insensitive. macOS: `.so`, `.dylib`
    or a framework's versioned library, so pass the path, not the bare name."""
    path = PurePath(relative_path.replace("\\", "/"))
    name = path.name
    if platform == "win32":
        return name.lower().endswith((".dll", ".pyd"))
    if platform == "linux":
        return name.endswith(".so") or ".so." in name
    if platform == "darwin":
        return name.endswith((".so", ".dylib")) or _is_framework_binary(path)
    raise ValueError(f"no shared-object rule for platform {platform!r}")


def bundled_shared_object(path: Path, relative_path: str, platform: str = sys.platform) -> bool:
    """`is_shared_object` for a file on disk; on macOS any Mach-O image counts
    too, whatever its name."""
    if is_shared_object(relative_path, platform):
        return True
    return platform == "darwin" and is_macho(path)
