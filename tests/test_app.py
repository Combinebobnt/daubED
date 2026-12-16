"""The real entry point, and the icon seam.

`daubed/app.py` is the first thing a user runs and the only path that reaches
`ui/theme.py`, so it is the one place where "it imports fine" is not enough.
`tests/test_bootstrap.py` mocks Popen and asserts only that DAUBED_READY_FILE
is passed in the environment (it never runs the module), so without this
file the entry point has no coverage at all.

Driven as a **subprocess**, because `main()` constructs a QApplication and
blocks in `exec_()`; neither is safe against the session-scoped QApplication
the rest of the suite shares.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from daubed.ui import icons
from tests import isolated_child

ROOT = Path(__file__).resolve().parents[1]
STARTUP_TIMEOUT = 60.0


def run_app(tmp_path, *args, ready_name: str = "ready", extra_env=None, wait_for=None):
    """Start `python -m daubed.app`, wait for the ready file, then stop it.

    Returns (ready_path, stdout, stderr). The app is terminated rather than
    left to exit, because exec_() runs until the window closes.

    **Addons are off unless a test turns them on.** The subprocess inherits
    the developer's environment and runs from the checkout, so a file left in
    the addon directory would otherwise run inside every test here, and an
    unconfirmed one would put up a modal nothing answers and hold the process
    until this timeout expires. `extra_env` is how the one test that is about
    the addon path says so.

    `wait_for` is a path to wait for as well as the ready file, for something
    `main()` does after signalling ready.
    """
    ready = tmp_path / ready_name
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        DAUBED_READY_FILE=str(ready),
        DAUBED_NO_ADDONS="1",
        # Cleared explicitly, the same reason `DAUBED_NO_ADDONS` is forced
        # above: a value left over in the developer's own shell must not
        # silently open a file at startup for every test but the one that
        # sets it on purpose.
        DAUBED_TEST_FILE_OPEN_QUEUE="",
        # The same for the perf trace: a stale value would record every
        # start, or append it to a file outside the test.
        DAUBED_PERF_TRACE="",
        DAUBED_PERF_TRACE_FILE="",
        # Set explicitly rather than inherited: the crash hook writes a dump
        # directory as its first act, and inheriting whatever the parent
        # process happens to hold would put a subprocess test's dumps in the
        # developer's own config directory.
        DAUBED_CRASH_DIR=str(tmp_path / "crashes"),
        # `main()` stores the confirmed-addon list on every start, so an
        # inherited config home would have it rewrite the developer's own.
        XDG_CONFIG_HOME=str(tmp_path / "config"),
    )
    env.update(extra_env or {})
    process = subprocess.Popen(
        isolated_child.python_argv(env, "-m", "daubed.app", *args),
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if ready.exists() and (wait_for is None or wait_for.exists()):
                break
            time.sleep(0.05)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
    return ready, stdout, stderr


def assert_started_cleanly(ready, stderr):
    assert ready.exists(), f"the app never signalled ready.\nstderr:\n{stderr}"
    assert "Traceback" not in stderr, f"startup raised:\n{stderr}"
    # Qt reports an unparseable style sheet on stderr and carries on, so a
    # broken theme is silent unless something looks for it.
    assert "Could not parse" not in stderr, f"style sheet rejected:\n{stderr}"


def test_the_entry_point_starts_and_signals_ready(tmp_path):
    """The launcher's whole handshake: bootstrap.py waits on this file to know
    the GUI came up, and keeps its progress window in front until it appears."""
    ready, _, stderr = run_app(tmp_path)
    assert_started_cleanly(ready, stderr)


def test_a_command_line_file_opens(tmp_path):
    from tests import hard_cases

    asset = hard_cases.paths()[0]
    ready, _, stderr = run_app(tmp_path, str(asset))
    assert_started_cleanly(ready, stderr)


def test_two_command_line_files_both_open(tmp_path):
    """The argv loop stopped at the first file that loaded until 2026-09-18.
    This harness can only see that the process came up cleanly, so the loop's
    own behaviour is pinned in-process by `_load_each`'s tests; what this adds
    is that a second path argument does not crash the startup path."""
    from tests import hard_cases

    asset = hard_cases.paths()[0]
    # A copy rather than a second hard case: two distinct paths is all the
    # argv loop cares about.
    second = tmp_path / "second.png"
    second.write_bytes(asset.read_bytes())
    ready, _, stderr = run_app(
        tmp_path, str(asset), str(second), ready_name="ready-two"
    )
    assert_started_cleanly(ready, stderr)


def test_a_bad_command_line_file_still_lets_the_app_signal_ready(tmp_path):
    """Regression test for an ordering bug found while writing these.

    A file that fails to load raises a **modal** dialog. When the ready-file
    touch came after the argv loop, that modal blocked before the launcher was
    ever told the GUI existed, so the launcher sat on its splash screen
    forever, in front of the very dialog waiting to be dismissed. Signalling
    ready first makes the window reachable whatever the argument turns out to
    be.
    """
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not a PNG")
    ready, _, stderr = run_app(tmp_path, str(bad), ready_name="ready-bad")
    assert_started_cleanly(ready, stderr)


def test_a_bad_file_open_relay_queue_entry_still_lets_the_app_signal_ready(
    tmp_path,
):
    """The same ordering hazard as the bad-command-line-file test above, on
    the file-open relay's drain instead of the argv loop.

    `DAUBED_TEST_FILE_OPEN_QUEUE` stands in for a `QFileOpenEvent`, which
    PyQt5 cannot construct on any platform for a test to raise directly. A
    queued path that fails to load reaches the same critical dialog the
    command-line path does; this proves `attach()`'s drain runs after the
    ready-file touch, not before it.
    """
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not a PNG")
    ready, _, stderr = run_app(
        tmp_path,
        ready_name="ready-relay-bad",
        extra_env={"DAUBED_TEST_FILE_OPEN_QUEUE": str(bad)},
    )
    assert_started_cleanly(ready, stderr)


def test_the_no_addons_flag_reaches_the_loader_and_is_not_read_as_a_file(tmp_path):
    """The recovery path when an addon breaks startup, driven the way a user
    would drive it.

    Only the *off* direction is exercised in a subprocess: the on direction
    would reach the consent prompt, and a modal nothing can answer holds the
    process until the timeout rather than failing. The marker file is what
    makes this an assertion about the addon never running, rather than about
    the flag merely being ignored as an argument.
    """
    root = tmp_path / "addons"
    root.mkdir()
    marker = tmp_path / "ran"
    (root / "loud.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
    )
    ready, _, stderr = run_app(
        tmp_path,
        "--no-addons",
        ready_name="ready-no-addons",
        extra_env={"DAUBED_NO_ADDONS": "", "DAUBED_ADDON_PATH": str(root)},
    )
    assert_started_cleanly(ready, stderr)
    assert not marker.exists()


#: Pre-agrees to one addon, in the config file the app itself will read.
#:
#: Run as its own process rather than written as an ini by hand: it goes
#: through the same `WindowSettings.for_app()` the entry point uses, so
#: whatever location and encoding that resolves to are the ones seeded, and a
#: hand-built file that quietly landed somewhere else would leave the test
#: waiting on a consent prompt nothing can answer.
CONFIRM_SOURCE = """
import sys
from pathlib import Path

from PyQt5.QtCore import QCoreApplication

QCoreApplication.setApplicationName("daubED")
QCoreApplication.setOrganizationName("daubED")

from daubed.addons import content_digest
from daubed.ui.settings import WindowSettings

path = Path(sys.argv[1]).resolve()
settings = WindowSettings.for_app()
settings.confirmed_addons = {(str(path), content_digest(path))}
settings.backend.sync()
"""


def test_a_confirmed_addon_registering_a_tool_still_lets_the_app_start(tmp_path):
    """The entry point with an addon tool in it, which is the one arrangement
    the panel could not survive.

    The tools panel built its buttons from the written row list while
    `set_document` walked the registry, so a registered addon raised
    `KeyError` inside the panel's constructor: no window, no ready file, a
    traceback, and a launcher left holding a splash screen for a GUI that was
    never coming. Both assertions are needed. The marker says the addon really
    ran and really registered, since a declined or failed one leaves a startup
    that is clean for the wrong reason, and the ready file says the window
    survived it.

    The config is redirected so the consent already stored is this test's and
    not the developer's, and so nothing here writes into a real config file.
    """
    root = tmp_path / "addons"
    root.mkdir()
    marker = tmp_path / "registered"
    addon = root / "demo_addon.py"
    addon.write_text(
        "from pathlib import Path\n"
        "\n"
        "from daubed.tools import TOOL_REGISTRY\n"
        "from daubed.tools.pencil import PencilTool\n"
        "\n"
        "\n"
        "class DemoTool(PencilTool):\n"
        "    name = 'demo_addon'\n"
        "    title = 'Demo'\n"
        "    status_tip = 'Draw the thing this addon draws.'\n"
        "\n"
        "\n"
        "TOOL_REGISTRY.register(DemoTool)\n"
        f"Path({str(marker)!r}).write_text('registered')\n"
    )
    config = tmp_path / "config"
    config.mkdir()
    env = {
        "XDG_CONFIG_HOME": str(config),
        "DAUBED_NO_ADDONS": "",
        "DAUBED_ADDON_PATH": str(root),
    }

    seed_env = dict(os.environ, QT_QPA_PLATFORM="offscreen", **env)
    seeded = subprocess.run(
        isolated_child.python_argv(seed_env, "-c", CONFIRM_SOURCE, str(addon)),
        cwd=str(ROOT),
        env=seed_env,
        capture_output=True,
        text=True,
    )
    assert seeded.returncode == 0, seeded.stderr

    ready, _, stderr = run_app(tmp_path, ready_name="ready-addon", extra_env=env)

    assert marker.exists(), f"the addon never registered.\nstderr:\n{stderr}"
    assert_started_cleanly(ready, stderr)


# Control: reverted by deleting the `window.run_addon_hooks()` call in
# `app.main`; this goes red, after the startup timeout.
def test_a_confirmed_addons_window_hook_runs_at_startup(tmp_path):
    """The positive control for `main()` running the window hooks at all: the
    in-process tests call `run_addon_hooks` themselves, so only a real start
    can see the call go missing. The marker records the host's window title,
    so it was written by a hook that really got a host."""
    root = tmp_path / "addons"
    root.mkdir()
    marker = tmp_path / "hooked"
    addon = root / "hook_addon.py"
    addon.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "from daubed.hooks import WINDOW_HOOKS, WindowHook\n"
        "\n"
        "\n"
        "def ready(host):\n"
        # Written aside and renamed: the wait ends the moment the name exists.
        f"    partial = Path({str(marker) + '.partial'!r})\n"
        "    partial.write_text(host.parent_widget.windowTitle())\n"
        f"    os.replace(partial, {str(marker)!r})\n"
        "\n"
        "\n"
        "WINDOW_HOOKS.register(WindowHook('hook_addon', ready))\n"
    )
    config = tmp_path / "config"
    config.mkdir()
    env = {
        "XDG_CONFIG_HOME": str(config),
        "DAUBED_NO_ADDONS": "",
        "DAUBED_ADDON_PATH": str(root),
    }
    seed_env = dict(os.environ, QT_QPA_PLATFORM="offscreen", **env)
    seeded = subprocess.run(
        isolated_child.python_argv(seed_env, "-c", CONFIRM_SOURCE, str(addon)),
        cwd=str(ROOT),
        env=seed_env,
        capture_output=True,
        text=True,
    )
    assert seeded.returncode == 0, seeded.stderr

    ready, _, stderr = run_app(
        tmp_path, ready_name="ready-hook", extra_env=env, wait_for=marker
    )

    assert marker.exists(), f"the window hook never ran.\nstderr:\n{stderr}"
    assert marker.read_text() == "daubED"
    assert_started_cleanly(ready, stderr)


# ----------------------------------------------------------------------
# What a command-line batch actually opens
# ----------------------------------------------------------------------

#: Runs the real `app.main()` on its own argv in a fresh process and prints
#: what the window holds once startup is done. `exec_` is replaced by a
#: function that pumps events, reports and closes the window, so the run ends
#: by itself; every `QMessageBox` is a recorder, since a batch must report on
#: the status bar and never prompt.
BATCH_OPEN_SOURCE = """
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication, QMessageBox

prompts = []


def recorder(name, answer):
    def handler(*args, **kwargs):
        prompts.append(name)
        return answer

    return staticmethod(handler)


QMessageBox.critical = recorder("critical", QMessageBox.Ok)
QMessageBox.warning = recorder("warning", QMessageBox.Ok)
QMessageBox.information = recorder("information", QMessageBox.Ok)
QMessageBox.question = recorder("question", QMessageBox.No)
QMessageBox.exec_ = lambda self: prompts.append("exec_") or QMessageBox.Ok

from daubed.ui import svg_size_dialog

svg_size_dialog.ask_svg_size = lambda *args: prompts.append("svg size") or None


def report(*_args):
    from daubed.ui.main_window import MainWindow

    app = QApplication.instance()
    for _ in range(10):
        app.processEvents()
    windows = [w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow)]
    for window in windows:
        print(f"scripts off: {window.addons_disabled}", flush=True)
    print(f"windows: {len(windows)}", flush=True)
    for window in windows:
        names = [None if e.path is None else Path(e.path).name for e in window._docset]
        print(f"opened: {names}", flush=True)
        print(f"status: {window.status_message}", flush=True)
        window.close()
    return 0


QApplication.exec_ = report

from daubed import app

code = app.main(["daubed", *sys.argv[1:]])
print(f"prompts: {prompts}", flush=True)
print(f"returned: {code}", flush=True)
"""


def _run_batch_open(
    tmp_path, *paths, extra_env=None, source=BATCH_OPEN_SOURCE
) -> list[str]:
    """`source` (`BATCH_OPEN_SOURCE` unless given) on `paths`, returning its
    stdout lines.

    The config directory is this test's own, so the child writes no real
    settings, and `DAUBED_TEST_FILE_OPEN_QUEUE` and the perf trace variables
    are cleared for the reasons `run_app` gives.
    """
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        XDG_CONFIG_HOME=str(config),
        DAUBED_NO_ADDONS="1",
        DAUBED_TEST_FILE_OPEN_QUEUE="",
        DAUBED_PERF_TRACE="",
        DAUBED_PERF_TRACE_FILE="",
        DAUBED_CRASH_DIR=str(tmp_path / "crashes"),
    )
    env.pop("DAUBED_READY_FILE", None)
    env.update(extra_env or {})
    done = subprocess.run(
        isolated_child.python_argv(env, "-c", source, *(str(path) for path in paths)),
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT,
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    return done.stdout.splitlines()


#: `BATCH_OPEN_SOURCE`'s harness, reporting the live theme instead.
THEME_STARTUP_SOURCE = BATCH_OPEN_SOURCE.replace(
    'print(f"windows: {len(windows)}", flush=True)',
    "from PyQt5.QtGui import QPalette\n"
    "    from daubed import session_log\n"
    "    from daubed.ui import themes\n"
    '    print(f"active: {themes.active_name()}", flush=True)\n'
    '    window_colour = app.palette().color(QPalette.Window).name()\n'
    '    print(f"window colour: {window_colour}", flush=True)\n'
    '    print(session_log.get_log_text(), flush=True)',
)


def test_a_stored_imported_theme_is_live_at_startup_and_a_bad_file_is_logged(tmp_path):
    """The window asks the registry, so only a real start can see the load go
    missing from before `apply_theme`."""
    themes_dir = tmp_path / "theme-folder"
    themes_dir.mkdir()
    (themes_dir / "blue-fire.json").write_text(
        '{"format": "daubED theme", "version": 1, "name": "Blue Fire",'
        ' "colours": {"window": "#102030"}}',
        encoding="utf-8",
    )
    (themes_dir / "bad.json").write_text("{", encoding="utf-8")
    stored = isolated_child.settings_file(tmp_path / "config")
    stored.parent.mkdir(parents=True)
    stored.write_text("[ui]\nwindow_theme=user:blue-fire\n", encoding="utf-8")

    lines = _run_batch_open(
        tmp_path,
        extra_env={"DAUBED_THEME_PATH": str(themes_dir)},
        source=THEME_STARTUP_SOURCE,
    )

    assert "active: user:blue-fire" in lines
    assert "window colour: #102030" in lines
    text = "\n".join(lines)
    assert "Theme applied: user:blue-fire" in text
    assert "bad.json not loaded" in text


def _write_small_png(path):
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.io import png_doc

    pixels = np.full((4, 4, 4), (200, 40, 40, 255), dtype=np.uint8)
    png_doc.save(
        Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L")]),
        path,
    )
    return path


def test_two_command_line_files_open_as_two_documents_in_argv_order(tmp_path):
    first = _write_small_png(tmp_path / "a.png")
    second = _write_small_png(tmp_path / "b.png")

    lines = _run_batch_open(tmp_path, first, second)

    assert lines[-5:-3] == ["windows: 1", "opened: ['a.png', 'b.png']"], lines
    assert "could not open" not in lines[-3], lines
    assert lines[-2:] == ["prompts: []", "returned: 0"], lines


def test_a_command_line_svg_opens_at_its_declared_size_without_asking(tmp_path):
    """The command line opens and never prompts, so an SVG's size question is
    skipped. Revert: drop `ask_options=False` from `app.main`'s `_load_each`;
    the recorder then answers Cancel, nothing opens and "svg size" is listed."""
    drawing = tmp_path / "a.svg"
    drawing.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="10"/>'
    )
    png = _write_small_png(tmp_path / "b.png")

    lines = _run_batch_open(tmp_path, drawing, png)

    assert lines[-5:-3] == ["windows: 1", "opened: ['a.svg', 'b.png']"], lines
    assert lines[-2:] == ["prompts: []", "returned: 0"], lines


# Control: reverted by removing the `addons_disabled` assignment from
# `app.main`; the disabled run reports False and this goes red.
def test_the_no_addons_switch_turns_scripts_off_and_its_absence_leaves_them_on(tmp_path):
    """`DAUBED_NO_ADDONS` is forced on by the harness. Turned off, an empty
    addon folder keeps any consent prompt out of the way."""
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    off = _run_batch_open(tmp_path / "off")
    empty = tmp_path / "addons"
    empty.mkdir()
    on = _run_batch_open(
        tmp_path / "on",
        extra_env={"DAUBED_NO_ADDONS": "", "DAUBED_ADDON_PATH": str(empty)},
    )

    assert "scripts off: True" in off, off
    assert "scripts off: False" in on, on


def test_a_batch_with_a_bad_file_opens_the_rest_and_names_it_without_a_prompt(tmp_path):
    """`daubed good.png bad.png` once opened the good one and said nothing,
    which reads as both having opened. A lone bad file keeps its modal; a
    batch reports on the status bar instead."""
    good = _write_small_png(tmp_path / "good.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"this is not a PNG at all\x00\x01\x02" * 8)

    lines = _run_batch_open(tmp_path, good, bad)

    assert lines[-5:] == [
        "windows: 1",
        "opened: ['good.png']",
        "status: Opened 1 of 2; could not open: bad.png",
        "prompts: []",
        "returned: 0",
    ], lines


#: Runs the real `app.main()` with the real event loop, closing the window
#: once it turns, after leaving an unparented `QWidget` behind as a stray
#: Python-owned top-level, and prints the order in which the two widgets and
#: the `QApplication` wrapper die. Holds only a weakref to the application:
#: a strong one would keep it alive past `main()` and change what is measured.
EXIT_TEARDOWN_SOURCE = """
import sys
import weakref

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QWidget

deaths = []
held = []
original_exec = QApplication.exec_


def close_once_running(*_args):
    from daubed.ui.main_window import MainWindow

    held.append(weakref.ref(QApplication.instance(), lambda _ref: deaths.append("app")))
    [window] = [w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow)]
    stray = QWidget()
    window.destroyed.connect(lambda *_: deaths.append("window"))
    stray.destroyed.connect(lambda *_: deaths.append("stray"))
    held.extend([window, stray])
    QTimer.singleShot(0, window.close)
    return original_exec()


QApplication.exec_ = close_once_running

from daubed import app

code = app.main(["daubed", *sys.argv[1:]])
print(f"deaths: {deaths}", flush=True)
for widget in ("window", "stray"):
    print(f"{widget} before app: {deaths.index(widget) < deaths.index('app')}", flush=True)
print(f"returned: {code}", flush=True)
"""


# Controls: restoring a bare `return app.exec_()` in `app.main` turns both
# lines False; dropping only the top-level sweep turns the stray's alone.
def test_quitting_deletes_the_widgets_before_the_application(tmp_path):
    """Returning from `main()` deallocates the `QApplication` wrapper, and
    PyQt5's destructor then deletes every Python-owned top-level from inside
    that dealloc, which segfaulted at exit. `offscreen` never showed the
    crash itself, so this pins the order instead: widgets first."""
    source = _write_small_png(tmp_path / "a.png")

    lines = _run_batch_open(tmp_path, source, source=EXIT_TEARDOWN_SOURCE)

    assert lines[-3:] == [
        "window before app: True",
        "stray before app: True",
        "returned: 0",
    ], lines


def test_run_script_runs_before_qt_is_touched(tmp_path):
    """A platform that does not exist aborts `QApplication(argv)`, so a clean
    exit with the file written proves the batch dispatch comes first. Not
    through `run_app`: a batch never touches the ready file, and that harness
    forces `DAUBED_NO_ADDONS=1`, which the batch refuses."""
    source = _write_small_png(tmp_path / "f.png")
    script = tmp_path / "s.py"
    script.write_text(
        "with daub.edit_pixels() as pixels:\n    pixels[0, 0] = (1, 2, 3, 255)\n"
    )
    empty = tmp_path / "addons"
    empty.mkdir()
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="does-not-exist",
        DAUBED_NO_ADDONS="",
        DAUBED_ADDON_PATH=str(empty),
        DAUBED_TEST_FILE_OPEN_QUEUE="",
        DAUBED_PERF_TRACE="",
        DAUBED_PERF_TRACE_FILE="",
        DAUBED_CRASH_DIR=str(tmp_path / "crashes"),
        XDG_CONFIG_HOME=str(tmp_path / "config"),
    )
    env.pop("DISPLAY", None)
    result = subprocess.run(
        isolated_child.python_argv(
            env, "-m", "daubed.app", "--run-script", str(script),
            "--output", str(tmp_path / "o"), str(source),
        ),
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "o" / "f.png").exists(), result.stderr
    assert "f.png: saved" in result.stderr


# ----------------------------------------------------------------------
# The icon seam
# ----------------------------------------------------------------------


def test_the_default_provider_supplies_the_drawn_set(qapp):
    """The drawn set is the module default rather than something `app.main()`
    installs, so a window built directly (every test, and the density tool)
    gets the same icons a real run does. `has_icons()` is what a toolbar
    consults to choose between text-only and icon-beside-text."""
    assert icons.provider().has_icons() is True
    assert not icons.icon("file-open").isNull()


def test_an_unknown_icon_name_raises_rather_than_returning_nothing(qapp):
    """A typo'd name resolving to a null icon is indistinguishable from the
    text-only default, so it would survive until someone installed a real set
    and wondered why one button stayed blank."""
    with pytest.raises(KeyError, match="not a known icon name"):
        icons.icon("file-opne")


def test_every_declared_name_resolves(qapp):
    """`is not None` alone would pass on a null QIcon, which is the exact
    thing a name with no artwork behind it returns, so this asserts the
    stronger form now that there is artwork to assert it against."""
    for name in icons.ICON_NAMES:
        assert not icons.icon(name).isNull(), name


def test_set_provider_returns_the_previous_one(qapp):
    """Returning the old provider is what lets a caller put it back without
    reaching into module state."""

    class Stub(icons.IconProvider):
        def has_icons(self) -> bool:
            return True

    original = icons.set_provider(Stub())
    try:
        assert icons.provider().has_icons() is True
    finally:
        restored = icons.set_provider(original)
    assert restored.has_icons() is True
    assert icons.provider() is original


def _pixel(icon, x=8, y=8):
    return icon.pixmap(16, 16).toImage().pixelColor(x, y).getRgb()


def _logged(fragment):
    from daubed import session_log

    return [line for line in session_log.get_log_text().splitlines() if fragment in line]


def test_an_empty_operation_icon_is_no_icon(qapp):
    assert icons.operation_icon("").isNull()


def test_an_operation_icon_name_resolves_through_the_vocabulary(qapp):
    assert _pixel(icons.operation_icon("layer-add")) == _pixel(icons.icon("layer-add"))
    with pytest.raises(KeyError, match="not a known icon name"):
        icons.operation_icon("file-opne")


def test_an_addon_prefixed_operation_icon_is_the_addons_own_png(qapp, write_png_icon):
    """The fixture's PNG is one flat colour, so any pixel says whose it is."""
    built = icons.operation_icon(f"addon:{write_png_icon()}")
    assert _pixel(built) == (0x80, 0x40, 0x20, 0xFF)


def test_the_artwork_free_provider_has_no_file_icons_either(qapp, write_png_icon):
    assert icons.IconProvider().file_icon(str(write_png_icon())).isNull()


def test_a_missing_addon_icon_file_is_no_icon_and_is_logged(qapp, tmp_path):
    """Not `QIcon(path).isNull()`, which is False for any filename at all."""
    missing = tmp_path / "absent.png"
    assert icons.DrawnIconProvider().file_icon(str(missing)).isNull()
    assert _logged(str(missing))


def test_an_addon_png_that_does_not_decode_is_no_icon_logged_once(qapp, write_png_icon):
    """A valid header with no image data behind it passes registration, which
    reads the header only, so the decoder is where it is caught."""
    path = str(write_png_icon(header_only=True))
    provider = icons.DrawnIconProvider()
    assert provider.file_icon(path).isNull()
    assert provider.file_icon(path).isNull()
    assert len(_logged("did not decode")) == 1


def test_an_addon_png_grown_past_the_limit_after_registration_is_not_decoded(
    qapp, write_png_icon
):
    """A real, decodable 300x300 image, so only the size check refuses it."""
    path = str(write_png_icon(width=300, height=300))
    assert icons.DrawnIconProvider().file_icon(path).isNull()
    assert _logged("300x300")


def test_an_addon_png_changed_on_disk_is_decoded_afresh(qapp, write_png_icon):
    """Cached by modification time as well as path, so a replaced file is
    not answered from the cache."""
    import os

    path = write_png_icon(width=16, height=16)
    provider = icons.DrawnIconProvider()
    assert [s.width() for s in provider.file_icon(str(path)).availableSizes()] == [16]
    stamp = path.stat().st_mtime_ns
    write_png_icon(width=8, height=8)
    os.utime(path, ns=(stamp + 10**9, stamp + 10**9))
    assert [s.width() for s in provider.file_icon(str(path)).availableSizes()] == [8]
