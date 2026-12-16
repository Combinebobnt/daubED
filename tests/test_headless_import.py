"""Guard test: daubed.core, daubed.io, daubed.ops and daubed.tools must import
with PyQt5 blocked from sys.modules.

This is the invariant that keeps the fidelity suite (PNG round-trip, history,
compositor cross-check) runnable headless, and it stops Qt types leaking into
the document model. See AGENTS.md's "Hard rules".

The module lists are discovered via pkgutil, not hand-maintained, so a new
`core/`- or `io/`-side module is covered automatically the moment it exists.

**Discovery only reaches inside those three packages**, so a top-level module
such as `daubed/addons.py` is covered by nothing unless it is named here. The
addon loader is named below for that reason: it runs before the window exists
and its whole test surface is headless, so a Qt import creeping into it would
otherwise be found only by whoever tried to test it next. The session log and
the crash report are named for the same reason and a sharper one: the crash
hook is installed before PyQt5 is imported at all, precisely so a broken Qt
install still produces a dump.
"""

import importlib
import pkgutil
import sys

import pytest

import daubed.core
import daubed.io
import daubed.ops
import daubed.tools

PYQT5_MODULES = ["PyQt5", "PyQt5.QtCore", "PyQt5.QtGui", "PyQt5.QtWidgets"]


def _reraise(name):
    # pkgutil.walk_packages silently swallows ImportError from a subpackage's
    # __init__ by default, which would under-report what this guard checks.
    raise


def _discover(package):
    names = [package.__name__]
    walker = pkgutil.walk_packages(
        package.__path__, prefix=package.__name__ + ".", onerror=_reraise
    )
    for info in walker:
        names.append(info.name)
    return names


def _pin_parent_attributes(monkeypatch, module_names):
    """Record each module's binding on its parent package, so the fresh
    imports below do not outlive this test.

    Importing a module sets it as an attribute of its parent package, and
    `monkeypatch.delitem`'s undo restores `sys.modules` only. Without this,
    `daubed.addons` the attribute and `sys.modules["daubed.addons"]` are two
    different module objects afterwards, each with its own module-level
    state, and `from daubed import addons` reads the attribute: measured, it
    made the loader file its report into one object and the diagnostics dialog
    read the other's, in whichever test happened to follow this file. The
    tools package is the same shape and would hand out a second, separate
    tool registry. Setting each attribute to what it already holds is what
    records it for restoration.
    """
    for name in module_names:
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and hasattr(parent, child):
            monkeypatch.setattr(parent, child, getattr(parent, child))


def _forget_first_imports(monkeypatch, before):
    """Drop, on undo, every daubed module this test imported for the first time.

    `monkeypatch.delitem` on a key that is absent records nothing, so a module
    nothing had loaded yet survives the test, bound to the fresh copies that
    the undo throws away. Measured: the core guard left eleven such modules
    behind (`daubed.core.derived` among them), and a later Normal Map run
    aborted the whole pytest process from inside a Qt slot. Popping and
    re-setting each one makes "absent" the value the undo restores, and the
    same for its binding on a surviving parent.
    """
    for name in sorted(set(sys.modules) - before):
        if name != "daubed" and not name.startswith("daubed."):
            continue
        module = sys.modules.pop(name)
        monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and getattr(parent, child, None) is module:
            delattr(parent, child)
            monkeypatch.setattr(parent, child, module, raising=False)


def _import_fresh_without_pyqt5(monkeypatch, module_names):
    _pin_parent_attributes(monkeypatch, module_names)
    for name in PYQT5_MODULES:
        monkeypatch.setitem(sys.modules, name, None)
    for name in module_names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    before = set(sys.modules)
    try:
        for name in module_names:
            importlib.import_module(name)
    finally:
        _forget_first_imports(monkeypatch, before)


def test_a_fresh_import_leaves_no_first_import_behind(monkeypatch):
    """A module first loaded by the guard must be gone afterwards, binding and
    all, or later code meets a second copy of every class it was built on."""
    import daubed

    monkeypatch.delitem(sys.modules, "daubed.edit_log", raising=False)
    monkeypatch.delattr(daubed, "edit_log", raising=False)
    with pytest.MonkeyPatch.context() as inner:
        _import_fresh_without_pyqt5(inner, ["daubed.edit_log"])
        assert "daubed.edit_log" in sys.modules
    assert "daubed.edit_log" not in sys.modules
    assert not hasattr(daubed, "edit_log")


def test_core_imports_without_pyqt5(monkeypatch):
    _import_fresh_without_pyqt5(monkeypatch, _discover(daubed.core))


def test_io_imports_without_pyqt5(monkeypatch):
    _import_fresh_without_pyqt5(monkeypatch, _discover(daubed.io))


def test_tools_import_without_pyqt5(monkeypatch):
    """Tools take integer image coordinates and an opaque modifier value, and
    reach the display only through `ToolContext.invalidate`, so they are
    testable without a QApplication and cannot depend on which widget happens
    to be showing the document.

    Guarded here rather than left to the docstring that claims it: the
    tool set keeps growing, and the claim would quietly stop being true the
    first time one of them reached for a Qt type.
    """
    _import_fresh_without_pyqt5(monkeypatch, _discover(daubed.tools))


def test_ops_import_without_pyqt5(monkeypatch):
    """Operations are a pure function of a document and a set of values, with
    no pointer events, so they are testable without a QApplication the same
    way tools are.

    `_discover` walks the whole package, so `daubed.ops.base` is covered here
    without a site of its own, the same way `daubed.tools.base` always has
    been by `test_tools_import_without_pyqt5` above.
    """
    _import_fresh_without_pyqt5(monkeypatch, _discover(daubed.ops))


def test_the_addon_loader_imports_without_pyqt5(monkeypatch):
    """The loader runs before there is an application object, and its consent
    prompt is injected rather than imported precisely so that discovery,
    hashing and rollback stay testable with no display. An import of the
    prompt module here would undo that quietly, since the loader would still
    work in every environment that happens to have Qt."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.addons"])


def test_the_command_registry_imports_without_pyqt5(monkeypatch):
    """The tool registry imports the keybind table when an addon registers a
    tool late, to refuse a reserved name, so a Qt import reaching the table
    would break addon registration with no display."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.ui.command_registry"])


def test_the_macro_store_imports_without_pyqt5(monkeypatch):
    """The store is a top-level module, so discovery never reaches it. It reads
    and writes files and nothing else, and its tests run with no display."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.macro_store"])


def test_the_preset_store_imports_without_pyqt5(monkeypatch):
    """A top-level module like the macro store, for the same reason: it
    reads and writes files, and its tests run with no display."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.preset_store"])


def test_the_recipe_store_imports_without_pyqt5(monkeypatch):
    """A top-level module like the macro store, for the same reason, and it
    pulls in the region runner, which must stay displayless with it."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.recipe_store"])


def test_the_theme_store_imports_without_pyqt5(monkeypatch):
    """A top-level module like the preset store, for the same reason, and it
    is what keeps a theme file's rules testable with no display."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.theme_store"])


def test_the_script_runner_imports_without_pyqt5(monkeypatch):
    """A top-level module like the store, so discovery never reaches it. The
    runner and its `daub` API are tested with no display, and a later
    command-line entry must be able to run a script without one."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.scripting"])


def test_the_console_session_imports_without_pyqt5(monkeypatch):
    """The console's compile decision and per-statement fold are tested with
    no display, so its window is the only Qt side of it."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.script_console"])


def test_the_batch_entry_imports_without_pyqt5(monkeypatch):
    """`app.main` hands `--run-script` to the batch entry before importing
    PyQt5, so a batch runs with no display. The save-loss sentences it shares
    with the window live in their own module for the same reason."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.save_losses", "daubed.batch"])


def test_the_edit_log_imports_without_pyqt5(monkeypatch):
    """Which history items are new is decided with no display, so its tests
    run over a real stack and the window only logs what it returns."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.edit_log"])


def test_the_crash_path_imports_without_pyqt5(monkeypatch):
    """The whole point of the crash hook is that it is installed before the
    first PyQt5 import, so a broken install or a missing platform plugin still
    writes a dump instead of vanishing. A Qt import reaching either module
    would undo that in exactly the case nothing else covers, and it would keep
    working everywhere Qt is fine."""
    _import_fresh_without_pyqt5(
        monkeypatch, ["daubed.session_log", "daubed.crash_report"]
    )


def test_the_perf_trace_imports_without_pyqt5(monkeypatch):
    """`core/` calls the recorder, so it must stay as displayless as `core/`;
    it reads the platform name only from a Qt the app has already loaded."""
    _import_fresh_without_pyqt5(monkeypatch, ["daubed.perf_trace_lines", "daubed.perf_trace"])
