"""Which bundled files are shared objects, per platform, by name alone.

The licence checks walk a bundle (or a PyInstaller TOC) for native code that
needs a notice. A predicate that only knew Linux's `.so` would find nothing in
a Windows bundle and so pass it silently, which is why the platform is an
argument rather than a guess: the checks are unit-tested on Linux against
Windows-shaped trees.
"""

from __future__ import annotations

import sys
from pathlib import PurePath


def is_shared_object(relative_path: str, platform: str = sys.platform) -> bool:
    """True when `relative_path`'s file name is a native library or extension
    module on `platform`. Linux: `.so` or a versioned `.so.N`. Windows: `.dll`
    or `.pyd`, in any case, since NTFS names are case-insensitive."""
    name = PurePath(relative_path.replace("\\", "/")).name
    if platform == "win32":
        return name.lower().endswith((".dll", ".pyd"))
    if platform == "linux":
        return name.endswith(".so") or ".so." in name
    raise ValueError(f"no shared-object rule for platform {platform!r}")
