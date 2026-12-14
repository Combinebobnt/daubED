#!/usr/bin/env python3
"""Report what Qt finds on this machine, for the head of a test run's log.

The suite's layout caps are measured against a real font at 96 DPI, and its
prompt tests show real message boxes. On a hosted runner neither is a given:
Qt's offscreen platform on Windows finds no fonts by itself (it reads
`QT_QPA_FONTDIR`), so there every label can measure as empty text, and a message box's
show path may need platform support the offscreen plugin lacks. When the
suite then fails by the hundred, this report says which of those it was.

Each case runs in its own child process under `faulthandler`, with its own
timeout, so a native crash or a hung platform plugin is reported as the
child's exit code instead of ending the report. The cases:

- fonts as Qt resolves them, with `QT_QPA_FONTDIR` unset, as inherited, and
  (on Windows) pointed at the system font folder;
- a bare `QMessageBox` and a bare `QDialog` shown, under `offscreen` and
  (on Windows) under the native `windows` plugin;
- fonts after adding the faces in the font folder as application fonts,
  substituting the requested default family and setting a named 12pt font;
- the screen's logical DPI as it comes, with `QT_FONT_DPI=96`, with
  `Qt.AA_Use96Dpi`, and without the high-DPI attributes the suite sets.

Every child starts Qt as the suite does, high-DPI attributes included.

It always exits 0: it reports, and the suite judges.

    python tools/qt_env_probe.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SAMPLE = "The quick brown fox jumps over 0123456789"
#: Per child. The first one pays for loading Qt cold, and the system font
#: folder child for scanning every font in it.
TIMEOUT = 30


def _font_line(label: str, font) -> str:
    from PyQt5.QtGui import QFontInfo

    info = QFontInfo(font)
    return (
        f"{label}: requested {font.family()!r} {font.pointSizeF():g}pt; "
        f"resolved {info.family()!r} {info.pointSizeF():g}pt {info.pixelSize()}px"
        f"{' fixed' if info.fixedPitch() else ''}"
    )


def _report_fonts(app) -> None:
    from PyQt5.QtGui import QFontDatabase, QFontMetrics

    print(f"platform: {app.platformName()}")
    print(f"families: {len(QFontDatabase().families())}")
    print(_font_line("general", QFontDatabase.systemFont(QFontDatabase.GeneralFont)))
    print(_font_line("fixed", QFontDatabase.systemFont(QFontDatabase.FixedFont)))
    print(_font_line("application", app.font()))
    print(f"sample advance: {QFontMetrics(app.font()).horizontalAdvance(SAMPLE)}px")
    screen = app.primaryScreen()
    if screen is not None:
        print(f"logical dpi: {screen.logicalDotsPerInchX():g} x {screen.logicalDotsPerInchY():g}")


def _child(case: str) -> None:
    import faulthandler

    faulthandler.enable()
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    # As the suite and the app start Qt, since high-DPI scaling changes how
    # the logical DPI is worked out; `bare` reads it without them.
    if case != "bare":
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if case == "aa96":
        QApplication.setAttribute(Qt.AA_Use96Dpi)
    app = QApplication([sys.argv[0]])
    if case in ("fonts", "aa96", "bare"):
        _report_fonts(app)
    elif case in ("messagebox", "dialog"):
        from PyQt5.QtWidgets import QDialog, QMessageBox

        if case == "messagebox":
            widget = QMessageBox(QMessageBox.Question, "probe", "probe")
        else:
            widget = QDialog()
        widget.show()
        app.processEvents()
        print(f"{case} shown, visible={widget.isVisible()}")
        widget.close()
    elif case == "named-font":
        _named_font(app)
    else:
        raise SystemExit(f"unknown case {case!r}")


def _named_font(app) -> None:
    from PyQt5.QtGui import QFont, QFontDatabase

    folder = os.environ.get("PROBE_FONT_DIR", "")
    faces = sorted(Path(folder).glob("*.ttf")) if folder else []
    added = [QFontDatabase.addApplicationFont(str(face)) for face in faces]
    loaded = sum(1 for ident in added if ident >= 0)
    print(f"added {loaded} of {len(faces)} faces from {folder or '(none)'}")
    requested = QFontDatabase.systemFont(QFontDatabase.GeneralFont).family()
    QFont.insertSubstitution(requested, "DejaVu Sans")
    app.setFont(QFont("DejaVu Sans", 12))
    _report_fonts(app)


def _run(title: str, case: str, **env_changes: str | None) -> None:
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    for key, value in env_changes.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    print(f"== {title}", flush=True)
    try:
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", case],
            env=env,
            capture_output=True,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired as late:
        _echo(late.stdout, late.stderr)
        print(f"   timed out after {TIMEOUT}s", flush=True)
        return
    _echo(done.stdout, done.stderr)
    print(f"   exit code {done.returncode}", flush=True)


def _echo(*streams: bytes | None) -> None:
    text = b"".join(stream or b"" for stream in streams).decode("utf-8", "replace")
    for line in text.splitlines():
        print(f"   {line}")


def main() -> int:
    try:
        _report()
    except BaseException as error:  # noqa: BLE001 (a report never fails the job)
        print(f"probe stopped early: {error!r}", flush=True)
    return 0


def _report() -> None:
    from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

    windows = sys.platform == "win32"
    inherited = os.environ.get("QT_QPA_FONTDIR")
    system_fonts = str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts") if windows else None
    python = sys.version.split()[0]
    print(f"Python {python} on {sys.platform}; Qt {QT_VERSION_STR}; PyQt5 {PYQT_VERSION_STR}")
    print(f"QT_QPA_PLATFORM={os.environ.get('QT_QPA_PLATFORM', '(unset)')}")
    print(f"QT_QPA_FONTDIR={inherited or '(unset)'}")

    _run("fonts, QT_QPA_FONTDIR unset", "fonts", QT_QPA_FONTDIR=None)
    if inherited:
        _run(f"fonts, QT_QPA_FONTDIR={inherited}", "fonts")
    if system_fonts:
        _run(f"fonts, QT_QPA_FONTDIR={system_fonts}", "fonts", QT_QPA_FONTDIR=system_fonts)
    for case in ("messagebox", "dialog"):
        _run(f"{case}, offscreen", case, QT_QPA_PLATFORM="offscreen")
        if windows:
            _run(f"{case}, windows plugin", case, QT_QPA_PLATFORM="windows")
    _run(
        "named font, QT_QPA_FONTDIR unset, faces added by hand",
        "named-font",
        QT_QPA_FONTDIR=None,
        PROBE_FONT_DIR=inherited or "",
    )
    _run("fonts, QT_FONT_DPI=96", "fonts", QT_FONT_DPI="96")
    _run("fonts, Qt.AA_Use96Dpi", "aa96")
    _run("fonts, no high-DPI attributes", "bare")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        _child(sys.argv[2])
    else:
        sys.exit(main())
