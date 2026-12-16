"""Entry point: installs the crash hooks, constructs the QApplication, applies
the theme, shows the main window.

Kept deliberately thin otherwise. Everything with behaviour lives in
`daubed.ui`, with one exception: the crash hooks below have to be installed
before a QApplication exists, so they cannot hang off the window and they live
here instead. `tests/test_crash_dialog.py` drives them.

**Nothing imports PyQt5 at module scope, and that is load-bearing.** The
launcher pip-installs PyQt5 into the venv on every start and does not capture
the child's stderr, so a broken install or a missing platform plugin is a live
first-launch failure, and it is exactly the failure a crash dump has to
survive. A `from PyQt5...` up here would run before `main()` and take the
process down before any hook existed. The residual uncovered window is
`import daubed` plus stdlib, which is small enough to state and accept.
"""

from __future__ import annotations

import faulthandler
import os
import platform
import sys
import threading
import traceback
import weakref
from importlib.resources import files
from pathlib import Path

from daubed import crash_report, session_log

#: The crash hook's whole state. Module globals rather than anything injected,
#: because the hook is installed before there is an object to hang it on.
_crash_host_ref: weakref.ReferenceType | None = None
_crash_rate_limiter = crash_report.RateLimiter()
_crash_suppressed: set[tuple] = set()
_crash_in_handler = False

#: Dumps this process wrote, which the sweep must not offer as reports from a
#: previous session. A crash early enough to happen before the sweep's own
#: timer fires (during the window's construction, or on the first turn of the
#: event loop) would otherwise be reported twice in a row, the second time in a
#: modal stacked on top of the first: seen directly under a real X server.
_dumps_this_session: set[Path] = set()

#: Held for the life of the process, and deliberately never closed: this is the
#: only thing that produces anything at all for a hard abort, and letting it be
#: garbage collected closes the fd `faulthandler` writes to, silently, in
#: exactly the case the file exists for.
_faulthandler_log_handle = None


def app_icon_path() -> Path:
    """The shipped application icon, as a real path.

    A function rather than a constant, and resolved through
    `importlib.resources` exactly the way `ui/help_pages.py` resolves the help
    directory, so both package resources fail the same way if `files()` ever
    returns something that is not a `pathlib.Path`. Qt-free, so the frozen
    build's self-check can call it before any application object exists.
    """
    return Path(str(files("daubed"))) / "app_icon.png"


def register_crash_host(window) -> None:
    """Name the window a crash dialog should be parented to.

    A weakref, so a closed window is not kept alive by the hook, and called at
    the very end of the window's construction rather than during it: a crash
    while building it would otherwise queue a dialog into an event loop that
    never starts. The next-launch sweep covers that case instead.
    """
    global _crash_host_ref
    _crash_host_ref = weakref.ref(window)


def _crash_host():
    """The registered window, or None once it is gone on either side.

    The weakref only tracks the Python wrapper, which can outlive the C++
    window it wraps; calling into that half-dead wrapper raises from inside a
    crash report. Guarded for the same reason as `_environment_text`: a
    PyQt5 that cannot be imported must not take the handler down.
    """
    host = _crash_host_ref() if _crash_host_ref is not None else None
    if host is None:
        return None
    try:
        from PyQt5 import sip

        if sip.isdeleted(host):
            return None
    except Exception:
        pass
    return host


def _environment_text() -> str:
    """The dump's environment block, or a plain-text stand-in.

    Guarded because the whole point of installing the hook first is to survive
    a PyQt5 that cannot be imported, and `diagnostics_text` reads Qt's own
    version constants. Dying here would replace the traceback the user needs
    with one about the handler.
    """
    try:
        from daubed.ui.diagnostics import diagnostics_text
        from daubed.ui.main_window import VERSION

        return diagnostics_text(VERSION)
    except Exception:
        return (
            "daubED: version unavailable (the user interface did not load)\n"
            f"Python: {platform.python_version()}\n"
            f"Platform: {platform.platform()}"
        )


def _perf_trace_text() -> str:
    """The perf trace's newest entries for the dump, when it was recording;
    empty otherwise, and empty rather than raising inside the crash hook."""
    try:
        from daubed import perf_trace

        if not perf_trace.is_enabled():
            return ""
        return perf_trace.text(last=crash_report.TRACE_ENTRIES)
    except Exception:
        return ""


def _open_crash_dialog(
    summary: str, dump_path: Path, dump_text: str, from_last_session: bool = False
):
    """Build and run the dialog, or fall back to leaving the dump on disk.

    The import is inside the function and inside the guard for the same reason
    `_environment_text` is guarded: a crash that happened because PyQt5 would
    not import cannot be reported with a Qt dialog, and trying is how the
    handler dies inside itself.
    """
    try:
        from daubed.ui.crash_dialog import CrashDialog

        dialog = CrashDialog(
            _crash_host(),
            summary=summary,
            dump_path=dump_path,
            dump_text=dump_text,
            from_last_session=from_last_session,
        )
        dialog.exec_()
        return dialog
    except Exception:
        session_log.error("Crash dialog could not be shown")
        return None


def _handle_exception(exc_type, exc_value, exc_tb) -> None:
    """The body both `sys.excepthook` and `threading.excepthook` run.

    **This changes behaviour, it does not only observe it.** An exception
    escaping a reimplemented Qt virtual (a `paintEvent`, a `mousePressEvent`)
    aborts the process under Python's default hook, measured here at rc 134.
    With this installed it does not, so a repeatedly raising paint handler
    keeps raising, and the rate limiter suppresses the dump rather than the
    exception. The dump is still worth more than the silent abort, which
    produced nothing, but Quit is the way out of a wedged canvas.
    """
    global _crash_in_handler
    if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    if _crash_in_handler:
        # A bug in this handler must never swallow the original traceback.
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    _crash_in_handler = True
    try:
        # On stderr as well as in the dump, always: a terminal-launched run
        # would otherwise show nothing at all where it used to show a
        # traceback, which is a worse regression than the one being fixed.
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        fingerprint = crash_report.fingerprint(exc_type, exc_tb)
        if not _crash_rate_limiter.should_write(fingerprint):
            # Once per fingerprint, not once per occurrence: a repaint storm
            # would otherwise evict every other line from the log ring with
            # copies of this one.
            if fingerprint not in _crash_suppressed:
                _crash_suppressed.add(fingerprint)
                session_log.error(f"Crash repeated, no further dumps for it: {exc_type.__name__}")
            return
        dump_dir = crash_report.crash_dir()
        text = crash_report.build_report(
            exc_type,
            exc_value,
            exc_tb,
            env_text=_environment_text(),
            log_text=session_log.get_log_text(),
            trace_text=_perf_trace_text(),
        )
        dump_path = crash_report.write_report(text, dump_dir)
        _dumps_this_session.add(dump_path)
        crash_report.prune(dump_dir)
        session_log.error(f"Crash report written to {dump_path}")
        summary = crash_report.extract_summary(text)
        if _crash_host() is not None:
            # Queued, never inline: this hook can fire from inside Qt's own
            # paint or event dispatch, and a nested modal there is how a second
            # crash lands inside the first.
            from PyQt5.QtCore import QTimer

            QTimer.singleShot(0, lambda: _open_crash_dialog(summary, dump_path, text))
    except Exception:
        # The original traceback already reached stderr at the top of this
        # block, so what is missing is why no dump joined it.
        traceback.print_exc()
    finally:
        _crash_in_handler = False


def _handle_thread_exception(args) -> None:
    # `threading.excepthook` takes one namedtuple where `sys.excepthook` takes
    # three positionals, which is the only reason this adapter exists.
    _handle_exception(args.exc_type, args.exc_value, args.exc_traceback)


def install_crash_hooks() -> None:
    """Put the dump path in place, before anything else can fail.

    `threading.excepthook` is installed for a future detached thread rather
    than for present coverage: `ops/kernel.py`'s pool re-raises a worker's
    exception on the calling thread, which `sys.excepthook` already sees.

    Scope: `faulthandler` covers SIGSEGV, SIGFPE, SIGABRT, SIGBUS and SIGILL.
    A plain `kill`, or a task manager's End Task, leaves no trace at all, and
    that is accepted rather than solvable here.
    """
    global _faulthandler_log_handle
    dump_dir = crash_report.crash_dir()
    try:
        dump_dir.mkdir(parents=True, exist_ok=True)
        # Rotate before enabling: `faulthandler.enable` opens this same file
        # for writing, which truncates it, and that would destroy a previous
        # session's hard abort before the sweep could ever surface it.
        crash_report.rotate_faulthandler_log(dump_dir)
        _faulthandler_log_handle = open(
            dump_dir / crash_report.FAULTHANDLER_LOG_NAME, "w"
        )
        faulthandler.enable(file=_faulthandler_log_handle)
    except OSError:
        # An unwritable crash directory must not stop the program starting.
        # The exception hooks below still work; only the native-abort log and
        # the dumps themselves are lost.
        session_log.error(f"Crash directory unusable: {dump_dir}")
    sys.excepthook = _handle_exception
    threading.excepthook = _handle_thread_exception


def sweep_pending_crash_reports() -> None:
    """Show whatever the last session left behind, then stop offering it.

    One dialog however many reports there are: five pending dumps as five
    sequential modals at startup is a program that looks hung, on exactly the
    launch a hard abort produces.
    """
    dump_dir = crash_report.crash_dir()
    pending = [
        path
        for path in crash_report.pending_reports(dump_dir)
        if path not in _dumps_this_session
    ]
    if not pending:
        return
    bodies = []
    lines = []
    for path in pending:
        text = path.read_text(encoding="utf-8", errors="replace")
        bodies.append(f"===== {path.name} =====\n{text}")
        lines.append(f"{path.name}: {crash_report.summary_for(path, text)}")
    if len(pending) == 1:
        summary = lines[0]
    else:
        summary = f"{len(pending)} crash reports from previous sessions:\n" + "\n".join(lines)
    session_log.warning(f"Crash reports found from a previous session: {len(pending)}")
    host = _crash_host()
    if host is not None:
        host._show_status_message(
            f"Crash report(s) from a previous session: {len(pending)}", 8000
        )
    shown = _open_crash_dialog(
        summary, pending[-1], "\n\n".join(bodies), from_last_session=True
    )
    # Only once the dialog really came up: `.reported` means "the user has seen
    # this", so retiring a report the dialog failed to show would lose it
    # silently, which is the one outcome worse than showing it twice.
    if shown is None:
        return
    for path in pending:
        crash_report.mark_reported(path)


def addon_registries() -> tuple:
    """Every registry an addon's code may file into, so a failing addon's
    entries roll back from all of them. A registry missing here leaves a
    failed addon half-loaded."""
    from daubed.hooks import WINDOW_HOOKS
    from daubed.ops import OPERATION_REGISTRY
    from daubed.tools import TOOL_REGISTRY

    return (TOOL_REGISTRY, OPERATION_REGISTRY, WINDOW_HOOKS)


def _delete_widgets_before_application(app, window) -> None:
    """Destroy the window and every other Python-owned top-level widget now.

    `main()` holds the only reference to the `QApplication`, which Python
    owns, so returning deallocates its wrapper, and PyQt5's `~QApplication`
    then deletes every Python-owned top-level from inside that dying
    wrapper's dealloc. Left to that path, quitting crashed at exit, measured
    on both the shipped wheel and the system Qt, most often after switching
    documents. Deleting them here, while the application and its wrapper are
    whole, takes the widgets out of that path.

    The sweep catches an unparented dialog some attribute kept alive, which
    deleting the window's own tree does not reach. A C++-owned top-level is
    left alone: its owner deletes it.
    """
    from PyQt5 import sip

    if not sip.isdeleted(window):
        sip.delete(window)
    for widget in app.topLevelWidgets():
        if not sip.isdeleted(widget) and sip.ispyowned(widget):
            sip.delete(widget)


def main(argv: list[str] | None = None) -> int:
    # **First, before the PyQt5 imports below and before anything that can
    # fail.** A traceback that reaches stderr and nowhere else is lost the
    # moment the terminal closes, which is unusable for a bug report.
    install_crash_hooks()

    argv = list(sys.argv if argv is None else argv)
    session_log.log_once(f"Started with arguments: {argv[1:]}")

    # Before any PyQt5 import, so a batch runs where no display exists. The
    # crash hooks stay: with no window to host a dialog they dump and print.
    from daubed import batch

    if batch.wants_batch(argv):
        return batch.main(argv)

    # Below the hook install, necessarily: as module-scope imports these ran
    # before `main()` began, so a broken PyQt5 crashed with no hook in place.
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication

    # Both must precede QApplication construction: Qt reads them when the
    # application object is created and ignores them afterwards. Without them
    # a HiDPI display renders the canvas at 1x and scales it up, which is
    # exactly the blurring this program exists to avoid.
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(argv)
    app.setApplicationName("daubED")
    app.setOrganizationName("daubED")

    # Set on the application, not per window: every dialog and every later
    # window inherits it, and the AppImage's desktop entry matches on the
    # window class rather than on this, so a missing icon here shows up only
    # in the running window's own titlebar.
    from PyQt5.QtGui import QIcon

    app.setWindowIcon(QIcon(str(app_icon_path())))

    # Installed immediately: a QFileOpenEvent (macOS "Open With", a drop on
    # the dock icon) can arrive before a window exists, or even before the
    # rest of this function runs, and nothing is delivered to a filter
    # installed after the fact, since events only reach it once Qt's own
    # event loop starts turning. The relay's queue is what keeps an event
    # arriving this early from being dropped on the floor; `attach()` below
    # drains it once there is a window to hand it to.
    from daubed.ui.file_open_relay import FileOpenRelay

    file_open_relay = FileOpenRelay()
    app.installEventFilter(file_open_relay)

    # Test-only seam, the same shape as `DAUBED_ADDON_PATH` below: a real
    # `QFileOpenEvent` cannot be constructed under PyQt5 on any platform, so
    # this is the only way a subprocess test can put something in the queue
    # this early, ahead of `attach()`'s drain further down.
    queued = os.environ.get("DAUBED_TEST_FILE_OPEN_QUEUE", "")
    for queued_path in queued.split(os.pathsep):
        if queued_path:
            file_open_relay.offer(Path(queued_path))

    from daubed.ui import themes
    from daubed.ui.main_window import VERSION, MainWindow
    from daubed.ui.settings import WindowSettings
    from daubed.ui.theme import apply_theme

    # The one place in the program that constructs a QSettings. Everywhere
    # else it is injected, so tests get a file of their own rather than
    # sharing the user's real config.
    #
    # Constructed *before* `apply_theme` so a stored Dark theme is up before
    # the first widget exists, no startup flash from opening light and
    # flipping dark a moment later. Kept below `setApplicationName`/
    # `setOrganizationName` above: `WindowSettings.for_app()`'s default
    # `QSettings()` constructor reads those two to find its config file, so
    # hoisting this any earlier would leave it unnamed and silently return
    # defaults, and a stored Dark theme would never apply at startup.
    settings = WindowSettings.for_app()
    theme_lines = themes.load_user_themes()
    apply_theme(app, settings.window_theme)
    session_log.log_once(f"daubED {VERSION}")
    # The active name, not the stored one: a stored imported theme whose file
    # has gone is on System.
    session_log.log_once(f"Theme applied: {themes.active_name()}")
    for line in theme_lines:
        session_log.log_once(line)

    # **Before the window, necessarily**: the tools panel, the menus and the
    # keybind table are all generated from the tool and operation registries
    # as the window is built, so an addon filed after that would be in the
    # registry and on no surface the user can reach.
    #
    # The cost is that a first-run consent prompt can come up before the
    # ready-file touch below, which is the ordering the launcher's own
    # always-on-top progress window is waiting on. `prompts.confirm_addon`
    # asks on top of other windows for that reason. A `.json` operation
    # addon never reaches that prompt at all: nothing executes, so there is
    # nothing to consent to.
    from daubed.addons import load_addons
    from daubed.ops import OPERATION_REGISTRY
    from daubed.ui import prompts

    confirmed = settings.confirmed_addons
    report = load_addons(
        addon_registries(),
        argv=argv,
        ask=lambda path, digest: prompts.confirm_addon(None, path),
        confirmed=confirmed,
        operation_registry=OPERATION_REGISTRY,
    )
    settings.confirmed_addons = confirmed
    if report.disabled_by:
        session_log.log_once(f"Addons: disabled ({report.disabled_by})")
    else:
        session_log.log_once(
            f"Addons: {len(report.loaded)} loaded, {len(report.declined)} declined, "
            f"{len(report.failed)} failed"
        )

    window = MainWindow(settings=settings)
    # The same switch keeps scripts from running; the setter regreys their rows.
    window.addons_disabled = bool(report.disabled_by)
    window.show()

    # The launcher waits on this file to know the GUI came up, and stops
    # showing its own progress window once it appears. Touched after show() so
    # it means "a window exists", not "a window was asked for".
    # bootstrap.py:247 and tests/test_bootstrap.py:306 both depend on it.
    #
    # **Before opening any command-line file, deliberately, and before
    # draining the file-open relay for the identical reason.** A file that
    # fails to load puts up a modal dialog, and a modal blocks here until
    # someone dismisses it, behind a launcher splash that is still waiting for
    # this very file and so never gets out of the way. Signalling first means
    # the window is real and reachable no matter what either source hands it.
    ready_file = os.environ.get("DAUBED_READY_FILE")
    if ready_file:
        Path(ready_file).touch()

    # `DAUBED_PERF_TRACE=1` turned recording on at import; the timers, the gc
    # hook and the `perf env` line need the window, and go in before any
    # file opens so a load at startup is traced.
    from daubed import perf_trace

    if perf_trace.is_enabled():
        from daubed.ui import perf_watch

        perf_watch.begin(window)
    # The last op and view lines are written on quiet, which a quit never
    # reaches; without this the file mirror ends before them.
    app.aboutToQuit.connect(lambda: perf_trace.flush_idle(force=True))

    # Addon window hooks run here: after the ready touch, so a hook cannot
    # hold the launcher's splash, and before either file source below, so a
    # bad-file modal cannot hold the hooks.
    window.run_addon_hooks()

    # Drained here, not right after construction: a queued path routes into
    # `_handle_dropped_files`, which can put up the same kind of modal the
    # comment above is written against. In practice this and the argv loop
    # below never compete for the same launch: Finder's Open With and a dock
    # drop deliver through the relay, not argv, so at most one of the two
    # ever has a path to offer.
    file_open_relay.attach(window)

    # Every trailing path argument opens as its own document. The launcher
    # forwards its own argv through, so `./LAUNCH_DAUBED_LinuxMac.sh a.png
    # b.png` opens both.
    #
    # **Through `_load_each`, never `_handle_dropped_files`**: the command
    # line opens, it never prompts. Routing here by construction puts the
    # destination prompt out of argv's reach, which is not the same as it
    # being unreachable because nothing is open yet: `attach()` runs just
    # above, so a queued file-open event can have left a document open.
    file_arguments = [
        argument for argument in argv[1:] if not argument.startswith("-")
    ]
    if file_arguments:
        opened, failed, _skipped = window._load_each(
            file_arguments, report_errors=len(file_arguments) == 1, ask_options=False
        )
        # A lone bad argument keeps the modal `report_errors` just asked for.
        # A batch suppressed it, so this is that batch's only report, and
        # without it `daubed good.png bad.png` would open one and say nothing,
        # which reads as the second file having opened too.
        if failed and len(file_arguments) > 1:
            shown = ", ".join(path.name for path in failed[:5])
            if len(failed) > 5:
                shown += f", and {len(failed) - 5} more"
            window._show_status_message(
                f"Opened {opened} of {len(file_arguments)}; "
                f"could not open: {shown}",
                8000,
            )

    # **After the ready-file touch, for the reason spelled out above it.** The
    # sweep raises a modal, and a modal before that touch leaves the launcher
    # sitting on an always-on-top splash waiting for the very file the modal is
    # blocking. That is exactly the launch a hard-abort dump comes from, so the
    # ordering matters most in the one case the sweep exists for.
    QTimer.singleShot(0, sweep_pending_crash_reports)

    exit_code = app.exec_()
    _delete_widgets_before_application(app, window)
    return exit_code


if __name__ == "__main__":
    # **Imported under its real name rather than calling the `main` defined
    # just above.** `python -m daubed.app` runs this file as `__main__`, and a
    # later `import daubed.app` (the window's own crash-host registration does
    # exactly that) then executes it a second time, giving two module objects
    # with two sets of the crash hook's globals: the installed hook would read
    # one and the window would register itself into the other, so a live crash
    # would write its dump and never open a dialog.
    from daubed.app import main as _main

    sys.exit(_main())
