"""The crash hooks and the dialog they open, in process and in a real one.

`CrashDialog.exec_()` is never called for real here. Under the `offscreen`
platform a modal nothing answers blocks forever at best, and an unpatched
`QMessageBox` aborts the run outright, which is the whole reason this dialog is
a plain `QDialog`. The hook-level tests put a recording stand-in in its place,
so the hook's own `exec_()` call never reaches a real one.

The subprocess half is where the crashes are real: a Qt virtual that raises,
an entry point whose PyQt5 import fails, and an actual `SIGSEGV`. None of the
three can be simulated in this process without also proving only that the
simulation works.
"""

from __future__ import annotations

import faulthandler
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from PyQt5.QtCore import QDir, QTimer
from PyQt5.QtWidgets import QApplication, QPushButton

from daubed import app as app_module
from daubed import crash_report
from daubed.ui.crash_dialog import CrashDialog
from tests import isolated_child
from tests.test_app import CONFIRM_SOURCE, ROOT, STARTUP_TIMEOUT, run_app

# ----------------------------------------------------------------------
# The dialog itself
# ----------------------------------------------------------------------


def test_the_live_dialog_shows_the_dump_and_offers_no_way_to_save(qapp, tmp_path):
    """No save button of any kind, deliberately: `save_file_as` would raise a
    second modal from inside this one, from a handler that may have fired
    inside Qt's own event dispatch."""
    dialog = CrashDialog(
        None,
        summary="RuntimeError: boom",
        dump_path=tmp_path / "crash-x.txt",
        dump_text="the dump body",
    )
    assert "the dump body" in dialog.text.toPlainText()
    labels = {button.text() for button in dialog.findChildren(QPushButton)}
    assert {"Copy to Clipboard", "Open Containing Folder", "Continue", "Quit"} <= labels
    assert not [label for label in labels if "Save" in label]
    dialog.deleteLater()


def test_return_continues_rather_than_quitting_or_copying(qapp, tmp_path):
    """Continue is the default because the program did survive, so pressing
    Return must not be how unsaved edits get thrown away. Asserted on the
    buttons rather than on their labels: an auto-default action button holding
    focus takes Return from the dialog's own default one, silently."""
    dialog = CrashDialog(
        None,
        summary="RuntimeError: boom",
        dump_path=tmp_path / "crash-x.txt",
        dump_text="the dump body",
    )
    defaults = {
        button.text()
        for button in dialog.findChildren(QPushButton)
        if button.isDefault() or button.autoDefault()
    }
    assert defaults == {"Continue"}
    dialog.deleteLater()


def _crash_button(dialog, label):
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == label)


def test_copy_to_clipboard_puts_the_whole_dump_on_the_clipboard(qapp, tmp_path):
    """This process's clipboard only: whether the desktop's clipboard picks it
    up is outside anything the offscreen platform can show."""
    dialog = CrashDialog(
        None,
        summary="RuntimeError: boom",
        dump_path=tmp_path / "crash-x.txt",
        dump_text="line one\nline two",
    )
    QApplication.clipboard().setText("something else")

    _crash_button(dialog, "Copy to Clipboard").click()

    assert QApplication.clipboard().text() == "line one\nline two"
    dialog.deleteLater()


def test_open_containing_folder_asks_for_the_dump_directory_not_the_file(
    qapp, tmp_path, monkeypatch
):
    from PyQt5.QtGui import QDesktopServices

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    dump = tmp_path / "crashes" / "crash-x.txt"
    dialog = CrashDialog(
        None, summary="RuntimeError: boom", dump_path=dump, dump_text="d"
    )

    _crash_button(dialog, "Open Containing Folder").click()

    # Qt's local-file form uses `/` on every OS, which Windows accepts.
    assert [url.toLocalFile() for url in opened] == [
        QDir.fromNativeSeparators(str(dump.parent))
    ]
    dialog.deleteLater()


def test_quit_quits_the_application_and_continue_only_closes_the_dialog(
    qapp, tmp_path, monkeypatch
):
    from PyQt5.QtWidgets import QDialog

    quits = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quits.append(1)))

    def _dialog():
        return CrashDialog(
            None, summary="s", dump_path=tmp_path / "c.txt", dump_text="d"
        )

    leaving = _dialog()
    _crash_button(leaving, "Quit").click()
    assert quits == [1]
    assert leaving.result() == QDialog.Rejected
    leaving.deleteLater()

    staying = _dialog()
    _crash_button(staying, "Continue").click()
    assert quits == [1]
    assert staying.result() == QDialog.Accepted
    staying.deleteLater()


def test_the_next_launch_dialog_offers_neither_continue_nor_quit(qapp, tmp_path):
    dialog = CrashDialog(
        None,
        summary="RuntimeError: boom",
        dump_path=tmp_path / "crash-x.txt",
        dump_text="the dump body",
        from_last_session=True,
    )
    labels = {button.text() for button in dialog.findChildren(QPushButton)}
    assert not {"Continue", "Quit"} & labels
    dialog.deleteLater()


def test_only_the_live_dialog_warns_about_the_state_the_program_is_in(qapp, tmp_path):
    """The warning is the stand-in for the save button this dialog does not
    have, so it has to be on the crash-time variant and absent from the
    next-launch one, where the program is fine and the crash is history."""
    from PyQt5.QtWidgets import QLabel

    from daubed.ui.crash_dialog import LIVE_WARNING

    def _labels(**kwargs):
        dialog = CrashDialog(
            None, summary="s", dump_path=tmp_path / "c.txt", dump_text="d", **kwargs
        )
        texts = [label.text() for label in dialog.findChildren(QLabel)]
        dialog.deleteLater()
        return texts

    assert LIVE_WARNING in _labels()
    assert LIVE_WARNING not in _labels(from_last_session=True)


# ----------------------------------------------------------------------
# The hooks, in process
# ----------------------------------------------------------------------


class _FakeDialog:
    """Records what it was built with instead of ever opening anything.

    It also records whether the handler was still on the stack at the moment it
    was constructed, which is what makes "the dialog is queued, never opened
    inline" a real assertion rather than a timing race: the hook can fire from
    inside Qt's own paint or event dispatch, and a modal opened there is how a
    second crash lands inside the first.
    """

    opened: list[dict] = []

    def __init__(self, parent, *, summary, dump_path, dump_text, from_last_session=False):
        _FakeDialog.opened.append(
            {
                "parent": parent,
                "summary": summary,
                "dump_path": dump_path,
                "dump_text": dump_text,
                "from_last_session": from_last_session,
                "inside_handler": app_module._crash_in_handler,
            }
        )

    def exec_(self) -> None:
        pass


@pytest.fixture
def fake_dialog(monkeypatch):
    from daubed.ui import crash_dialog

    _FakeDialog.opened = []
    monkeypatch.setattr(crash_dialog, "CrashDialog", _FakeDialog)
    return _FakeDialog


@pytest.fixture(autouse=True)
def no_inherited_crash_host(monkeypatch):
    """Every `MainWindow` registers itself as the crash host, so without this
    a test here inherits whichever window another module built last, live or
    already deleted, and the sweep calls into it."""
    monkeypatch.setattr(app_module, "_crash_host_ref", None)


@pytest.fixture
def crash_hooks(monkeypatch):
    """Install the real hooks for one test and put everything back after.

    **Whatever faulthandler was doing before is restored, never a flat
    `disable()`.** pytest enables it at `pytest_configure` against a dup of
    stderr and restores only at `pytest_unconfigure`, so an unconditional
    disable in a mid-session teardown silences it for the rest of the run, and
    that dump is the only evidence anyone has of an open, still unreproduced
    interpreter abort during the suite.
    """
    was_enabled = faulthandler.is_enabled()
    old_excepthook = sys.excepthook
    old_thread_excepthook = threading.excepthook
    old_host = app_module._crash_host_ref

    app_module.install_crash_hooks()
    # Cleared, not merely restored afterwards: a window another module left
    # registered would make a test here queue a *real* modal dialog into the
    # shared event loop, which the next test's own `processEvents` would then
    # open, and an unanswered modal offscreen takes the whole run down.
    app_module._crash_host_ref = None
    app_module._crash_rate_limiter = crash_report.RateLimiter()
    app_module._crash_suppressed = set()
    app_module._dumps_this_session = set()
    try:
        yield app_module
    finally:
        sys.excepthook = old_excepthook
        threading.excepthook = old_thread_excepthook
        app_module._crash_host_ref = old_host
        app_module._crash_rate_limiter = crash_report.RateLimiter()
        app_module._crash_suppressed = set()
        app_module._dumps_this_session = set()
        if was_enabled:
            faulthandler.enable()
        else:
            faulthandler.disable()


def _raise_through_the_event_loop(message: str) -> None:
    def _boom():
        raise RuntimeError(message)

    QTimer.singleShot(0, _boom)
    for _ in range(20):
        QApplication.processEvents()


def test_an_unhandled_exception_writes_one_dump_and_opens_one_dialog(
    qapp, crash_dir, crash_hooks, fake_dialog, prompt
):
    from daubed.ui.main_window import MainWindow

    window = MainWindow()
    window.show()
    QApplication.processEvents()
    try:
        _raise_through_the_event_loop("deliberate test crash")

        dumps = list(crash_dir.glob("crash-*.txt"))
        assert len(dumps) == 1
        assert "RuntimeError: deliberate test crash" in dumps[0].read_text()

        assert len(fake_dialog.opened) == 1
        opened = fake_dialog.opened[0]
        assert opened["summary"] == "RuntimeError: deliberate test crash"
        assert opened["dump_path"] == dumps[0]
        assert opened["from_last_session"] is False
        assert opened["parent"] is window
        # Queued, not inline: the handler had already returned.
        assert opened["inside_handler"] is False
    finally:
        window.close()
        window.deleteLater()


def test_the_dump_carries_the_session_log_and_the_environment_block(
    qapp, crash_dir, crash_hooks, fake_dialog
):
    from daubed import session_log

    session_log.log_once("Started with arguments: []")
    _raise_through_the_event_loop("deliberate test crash")

    text = next(iter(crash_dir.glob("crash-*.txt"))).read_text()
    assert "Started with arguments: []" in text
    assert "daubED: " in text
    assert "Qt: " in text


def test_a_repeated_crash_writes_one_dump_and_says_so_once(
    qapp, crash_dir, crash_hooks, fake_dialog
):
    """The rate limiter suppresses the dump, not the exception, so the log line
    saying so has to be written once per fingerprint rather than once per
    occurrence: a raising paint handler would otherwise evict everything else
    from the ring with copies of it."""
    from daubed import session_log

    def _boom():
        raise RuntimeError("same place every time")

    for _ in range(4):
        QTimer.singleShot(0, _boom)
        for _ in range(10):
            QApplication.processEvents()

    assert len(list(crash_dir.glob("crash-*.txt"))) == 1
    lines = session_log.get_log_text().splitlines()
    assert sum("Crash repeated" in line for line in lines) == 1


def test_a_failure_inside_the_handler_still_leaves_the_original_traceback(
    qapp, crash_dir, crash_hooks, fake_dialog, monkeypatch, capsys
):
    """An unwritable crash directory or a full disk must cost the dump and
    nothing else. A handler that raised here would replace a useful traceback
    with a useless one, about itself."""

    def _refuse(text, dump_dir):
        raise OSError("no space left on device")

    monkeypatch.setattr(crash_report, "write_report", _refuse)
    try:
        raise RuntimeError("deliberate test crash")
    except RuntimeError:
        # Called directly, not through the event loop: Qt swallows whatever a
        # hook raises, so a hook that raised would look identical from there.
        sys.excepthook(*sys.exc_info())

    assert fake_dialog.opened == []
    captured = capsys.readouterr().err
    assert "RuntimeError: deliberate test crash" in captured


def test_a_keyboard_interrupt_is_not_treated_as_a_crash(qapp, crash_dir, crash_hooks):
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    assert not list(crash_dir.glob("crash-*.txt"))


def test_a_thread_exception_reaches_the_same_handler(
    qapp, crash_dir, crash_hooks, fake_dialog
):
    def _boom():
        raise RuntimeError("crash on a worker thread")

    thread = threading.Thread(target=_boom)
    thread.start()
    thread.join()

    dumps = list(crash_dir.glob("crash-*.txt"))
    assert len(dumps) == 1
    assert "crash on a worker thread" in dumps[0].read_text()


# ----------------------------------------------------------------------
# The next-launch sweep
# ----------------------------------------------------------------------


def _write_pending(crash_dir, message: str) -> Path:
    text = crash_report.build_report(
        RuntimeError, RuntimeError(message), None, env_text="env", log_text="(empty)"
    )
    return crash_report.write_report(text, crash_dir)


def test_the_sweep_reports_a_pending_dump_once_and_marks_it(qapp, crash_dir, fake_dialog):
    path = _write_pending(crash_dir, "old crash")

    app_module.sweep_pending_crash_reports()

    assert len(fake_dialog.opened) == 1
    opened = fake_dialog.opened[0]
    assert "RuntimeError: old crash" in opened["summary"]
    assert opened["from_last_session"] is True
    assert not path.exists()
    assert path.with_name(path.name + ".reported").exists()

    # And never again: a second sweep has nothing left to offer.
    app_module.sweep_pending_crash_reports()
    assert len(fake_dialog.opened) == 1


def test_the_sweep_raises_one_dialog_however_many_dumps_are_waiting(
    qapp, crash_dir, fake_dialog
):
    """Five pending dumps as five sequential modals at startup is a program
    that looks hung, on exactly the launch a hard abort produces."""
    paths = []
    for index in range(3):
        paths.append(_write_pending(crash_dir, f"old crash {index}"))
        time.sleep(0.01)

    app_module.sweep_pending_crash_reports()

    assert len(fake_dialog.opened) == 1
    opened = fake_dialog.opened[0]
    for index, path in enumerate(paths):
        assert f"old crash {index}" in opened["summary"]
        assert path.name in opened["summary"]
        assert path.with_name(path.name + ".reported").exists()


def test_the_sweep_survives_a_host_whose_qt_side_is_already_deleted(
    qapp, crash_dir, fake_dialog
):
    """The weakref tracks the Python wrapper, which can outlive the C++
    window. A sweep that called into it raised from inside the report path
    and left the dump pending; it must fall back to no host instead."""
    from PyQt5 import sip

    from daubed.ui.main_window import MainWindow

    window = MainWindow()
    assert app_module._crash_host() is window
    sip.delete(window)
    QApplication.processEvents()
    path = _write_pending(crash_dir, "old crash")

    app_module.sweep_pending_crash_reports()

    assert len(fake_dialog.opened) == 1
    assert fake_dialog.opened[0]["parent"] is None
    assert path.with_name(path.name + ".reported").exists()


def test_the_sweep_does_nothing_when_there_is_nothing_pending(qapp, crash_dir, fake_dialog):
    app_module.sweep_pending_crash_reports()
    assert fake_dialog.opened == []


def test_a_report_the_dialog_could_not_show_stays_pending(qapp, crash_dir, monkeypatch):
    """`.reported` means the user has seen it, so a dialog that failed to open
    must leave the report for next launch. Retiring it anyway loses it
    silently, which is worse than showing it twice."""
    from daubed.ui import crash_dialog

    def _refuse(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(crash_dialog, "CrashDialog", _refuse)
    path = _write_pending(crash_dir, "old crash")

    app_module.sweep_pending_crash_reports()

    assert path.exists()
    assert not path.with_name(path.name + ".reported").exists()


def test_the_sweep_leaves_this_session_own_crash_alone(
    qapp, crash_dir, crash_hooks, fake_dialog
):
    """A crash early enough to beat the sweep's own timer (during the window's
    construction, or on the first turn of the event loop) was reported twice
    in a row, the second time in a modal stacked on top of the first. Seen
    directly under a real X server, not reasoned about."""
    _raise_through_the_event_loop("deliberate test crash")
    assert len(list(crash_dir.glob("crash-*.txt"))) == 1
    before = len(fake_dialog.opened)

    app_module.sweep_pending_crash_reports()

    assert len(fake_dialog.opened) == before
    assert not any(opened["from_last_session"] for opened in fake_dialog.opened)


# ----------------------------------------------------------------------
# Real crashes, in real processes
# ----------------------------------------------------------------------

#: An addon patching `MainWindow.showEvent` to raise. A Qt virtual rather than
#: a queued slot on purpose: an exception escaping a reimplemented virtual is
#: the case that aborts the process outright under Python's default hook, so it
#: is the one the hook has to change.
RAISING_VIRTUAL_ADDON = """
from daubed.ui.main_window import MainWindow


def _boom(self, event):
    raise RuntimeError('deliberate test crash')


MainWindow.showEvent = _boom
"""

#: An addon that segfaults for real, a short while after the window is up.
SEGFAULTING_ADDON = """
import faulthandler

from PyQt5.QtCore import QTimer

from daubed.ui.main_window import MainWindow

_original = MainWindow.showEvent


def _show(self, event):
    _original(self, event)
    QTimer.singleShot(300, faulthandler._sigsegv)


MainWindow.showEvent = _show
"""


#: An addon asserting that the hook the process installed and the one the
#: window registers itself into are the same module's.
ONE_MODULE_ADDON = """
import sys
from pathlib import Path

from daubed import app

if sys.excepthook is app._handle_exception:
    Path({marker!r}).write_text('one module')
"""


def _addon_env(tmp_path, source: str, name: str) -> dict:
    """Write an addon, pre-agree to it, and return the env that runs it.

    Through the same `WindowSettings.for_app()` the entry point uses, the way
    `test_app.py` already does it: a hand-built ini that landed somewhere else
    would leave the process waiting on a consent prompt nothing can answer.
    """
    root = tmp_path / name
    root.mkdir()
    addon = root / f"{name}.py"
    addon.write_text(source)
    config = tmp_path / f"{name}-config"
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
    return env


def test_a_raising_qt_virtual_writes_a_dump_and_the_window_still_comes_up(tmp_path):
    """The behaviour change this whole feature carries, driven end to end: an
    exception escaping a reimplemented virtual ends the process under Python's
    own hook, with no dump and no window. Reverting the `install_crash_hooks()`
    call turns this into exit code 134 and an empty crash directory."""
    env = _addon_env(tmp_path, RAISING_VIRTUAL_ADDON, "raiser")
    ready, _, stderr = run_app(tmp_path, ready_name="ready-virtual", extra_env=env)

    assert ready.exists(), f"the app never signalled ready.\nstderr:\n{stderr}"
    dumps = list((tmp_path / "crashes").glob("crash-*.txt"))
    assert len(dumps) == 1, f"stderr:\n{stderr}"
    assert "RuntimeError: deliberate test crash" in dumps[0].read_text()


def test_a_real_dump_names_no_user_even_from_a_path_outside_home(tmp_path):
    """The real crash path, with the crashing addon on a drive mounted under
    the user's name rather than under home, which is where Linux desktops put
    removable media. The dump must name no user anywhere."""
    import getpass

    user = getpass.getuser()
    root = tmp_path / "media" / user / "stick"
    root.mkdir(parents=True)
    addon = root / "stick.py"
    addon.write_text(RAISING_VIRTUAL_ADDON)
    config = tmp_path / "stick-config"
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
    ready, _, stderr = run_app(tmp_path, ready_name="ready-media", extra_env=env)
    assert ready.exists(), f"the app never signalled ready.\nstderr:\n{stderr}"
    dumps = list((tmp_path / "crashes").glob("crash-*.txt"))
    assert len(dumps) == 1, f"stderr:\n{stderr}"
    text = dumps[0].read_text()
    assert "RuntimeError: deliberate test crash" in text

    assert f"{os.sep}{user}{os.sep}" not in text


def test_a_real_sessions_log_opens_with_its_startup_version_theme_and_addon_lines(
    tmp_path,
):
    """Help > Session Log and a crash dump show the same `get_log_text()`, and
    these four lines are written only by `main()`, so a real launch is the one
    place they can be seen. The crash is raised at the window's first show,
    after all four have been logged."""
    from daubed import __version__ as VERSION

    env = _addon_env(tmp_path, RAISING_VIRTUAL_ADDON, "startlines")
    ready, _, stderr = run_app(tmp_path, ready_name="ready-start-lines", extra_env=env)

    assert ready.exists(), f"the app never signalled ready.\nstderr:\n{stderr}"
    dumps = list((tmp_path / "crashes").glob("crash-*.txt"))
    assert len(dumps) == 1, f"stderr:\n{stderr}"
    text = dumps[0].read_text()
    assert "Started with arguments: []" in text
    assert f"] daubED {VERSION}\n" in text
    assert "] Theme applied: " in text
    assert "] Addons: 1 loaded, 0 declined, 0 failed" in text


def test_the_running_entry_point_and_the_imported_one_are_one_module(tmp_path):
    """`python -m daubed.app` runs this file as `__main__`, and the window's
    own crash-host registration imports it again under its real name. Without
    the `__main__` block importing `main` back rather than calling the one
    defined beside it, there are two module objects with two sets of the
    hook's globals: the installed hook reads one and the window registers into
    the other, so a live crash writes its dump and never opens a dialog."""
    marker = tmp_path / "one-module"
    env = _addon_env(
        tmp_path, ONE_MODULE_ADDON.format(marker=str(marker)), "onemodule"
    )
    ready, _, stderr = run_app(tmp_path, ready_name="ready-one-module", extra_env=env)

    assert ready.exists(), f"the app never signalled ready.\nstderr:\n{stderr}"
    assert marker.exists(), f"two copies of daubed.app were loaded.\nstderr:\n{stderr}"


def test_a_crash_before_pyqt5_is_importable_still_writes_a_dump(tmp_path):
    """The failure the hook is installed first for: the launcher pip-installs
    PyQt5 on every start and does not capture the child's stderr, so a broken
    install is a live first-launch case. Reverting the Qt imports in `main()`
    back to module scope leaves the crash directory empty, because the import
    then fails before `main()` ever runs."""
    shim = tmp_path / "shim" / "PyQt5"
    shim.mkdir(parents=True)
    (shim / "__init__.py").write_text("raise ImportError('deliberately broken PyQt5')\n")
    crashes = tmp_path / "crashes"

    finished = subprocess.run(
        [sys.executable, "-m", "daubed.app"],
        cwd=str(ROOT),
        env=dict(
            os.environ,
            QT_QPA_PLATFORM="offscreen",
            PYTHONPATH=str(tmp_path / "shim"),
            DAUBED_CRASH_DIR=str(crashes),
            DAUBED_NO_ADDONS="1",
            DAUBED_TEST_FILE_OPEN_QUEUE="",
        ),
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT,
    )

    assert finished.returncode != 0
    dumps = list(crashes.glob("crash-*.txt"))
    assert len(dumps) == 1, f"stderr:\n{finished.stderr}"
    text = dumps[0].read_text()
    assert "deliberately broken PyQt5" in text
    # The environment block falls back rather than dying inside the handler.
    assert "the user interface did not load" in text


def test_a_real_segfault_is_caught_and_surfaces_on_the_next_launch(tmp_path):
    """The one leg a unit test cannot stand in for. `faulthandler` writes to a
    file descriptor, so a handle that gets garbage collected leaves this file
    empty, silently, in exactly the case it exists for."""
    crashes = tmp_path / "crashes"
    env = _addon_env(tmp_path, SEGFAULTING_ADDON, "segfaulter")
    ready = tmp_path / "ready-segv"
    child_env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        DAUBED_READY_FILE=str(ready),
        DAUBED_CRASH_DIR=str(crashes),
        DAUBED_TEST_FILE_OPEN_QUEUE="",
        **env,
    )
    process = subprocess.Popen(
        isolated_child.python_argv(child_env, "-m", "daubed.app"),
        cwd=str(ROOT),
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, stderr = process.communicate(timeout=STARTUP_TIMEOUT)

    # Windows has no signal deaths: faulthandler's `_sigsegv` raises SIGSEGV
    # again once its handler has run, and the C runtime's default action for
    # a raised signal is `_exit(3)`. The log line below tells it from abort().
    expected = 3 if sys.platform == "win32" else -11
    assert process.returncode == expected, (
        f"expected SIGSEGV ({expected}), got {process.returncode}\nstderr:\n{stderr}"
    )
    log_text = (crashes / "faulthandler.log").read_text()
    assert "Segmentation fault" in log_text

    # Second launch: the log rotates into the pending queue before this
    # session's own faulthandler.enable() truncates it.
    ready2, _, stderr2 = run_app(
        tmp_path,
        ready_name="ready-after-segv",
        extra_env={"DAUBED_CRASH_DIR": str(crashes)},
    )
    assert ready2.exists(), f"the app never signalled ready.\nstderr:\n{stderr2}"
    rotated = list(crashes.glob(f"crash-*{crash_report.FAULTHANDLER_INFIX}*"))
    assert len(rotated) == 1, f"stderr:\n{stderr2}"
    assert "Segmentation fault" in rotated[0].read_text()
    assert (
        crash_report.summary_for(rotated[0], rotated[0].read_text())
        == crash_report.FAULTHANDLER_SUMMARY
    )
