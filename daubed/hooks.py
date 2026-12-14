"""Window hooks: the registry a Python addon files a window-ready callback in.

A tool or an operation is a thing the window offers; a window hook is code that
wants the window itself, to open a modeless panel, follow edits, open a
document or add a menu row. It is handed an `AddonHost` (`ui/addon_host.py`),
never the window: the host is the whole surface an addon may rely on, and the
window's private methods stay free to change.

**Qt-free, like `core/`**, so the loader can roll a failing addon's hooks back
alongside its tools and operations without importing any widget code. The
registry is sealed at import with nothing in its builtin tier: every hook is an
addon's, which is what lets the loader's rollback and the test suite's leak
check see them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from daubed.core.history.commands import LayerWriteRefused
from daubed.core.registry import Registry


@dataclass(frozen=True)
class WindowHook:
    """A named callable run once, when the main window is up.

    `on_window_ready(host)` runs after the window is shown and before any
    command-line file opens. Anything carrying a `name` and an
    `on_window_ready` registers just as well; this is the convenient shape.
    """

    name: str
    on_window_ready: Callable[[Any], None]


WINDOW_HOOKS = Registry("window hook")
WINDOW_HOOKS.seal_builtins()


__all__ = ["LayerWriteRefused", "WINDOW_HOOKS", "WindowHook"]
