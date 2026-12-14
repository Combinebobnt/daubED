"""Child processes of the app whose settings live in a test's own directory.

A subprocess test isolates the child's config by pointing `XDG_CONFIG_HOME`
at a directory of its own. That is all Linux needs: the app's one
`QSettings()` is native format there, a file under that variable. On Windows
the native format is the registry, which no environment variable redirects,
so a child left alone would read and write the real user's settings. There
the child is started through a short bootstrap that switches Qt's default
format to an ini file under the same directory before running what the test
asked for. Linux children run exactly as before, so they still exercise the
native store users have.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

#: What `app.py` names the organization and the application, which Qt joins
#: into the settings file's path.
ORGANIZATION = APPLICATION = "daubED"

#: Whether children need the ini redirect: everywhere but Windows the native
#: format is already a file `XDG_CONFIG_HOME` moves.
REDIRECTS_TO_INI = sys.platform == "win32"

# argv: the config directory, then `-m module` or `-c source`, then the
# arguments the child itself receives.
_INI_BOOTSTRAP = """
import runpy
import sys

from PyQt5.QtCore import QSettings

QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, sys.argv[1])
mode, target, rest = sys.argv[2], sys.argv[3], sys.argv[4:]
if mode == "-m":
    sys.argv = [target, *rest]  # run_module puts the module's path first
    runpy.run_module(target, run_name="__main__", alter_sys=True)
elif mode == "-c":
    sys.argv = ["-c", *rest]
    exec(compile(target, "<string>", "exec"), {"__name__": "__main__"})
else:
    sys.exit(f"isolated_child: expected -m or -c, got {mode!r}")
"""


def ini_redirected_argv(config_dir, *argv: str) -> list[str]:
    """`argv` run with Qt's default settings format an ini under `config_dir`."""
    return [sys.executable, "-c", _INI_BOOTSTRAP, str(config_dir), *argv]


def python_argv(env: Mapping[str, str], *argv: str) -> list[str]:
    """The command running `python *argv` (`-m module` or `-c source`, then
    the child's arguments) with its settings under `env["XDG_CONFIG_HOME"]`.

    Raises `KeyError` when `env` names no config directory, since a child
    without one would use the developer's own settings.
    """
    config_dir = env["XDG_CONFIG_HOME"]
    if argv[:1] not in (("-m",), ("-c",)):
        raise ValueError(f"expected -m or -c first, got {argv[:1]}")
    if REDIRECTS_TO_INI:
        return ini_redirected_argv(config_dir, *argv)
    return [sys.executable, *argv]


def settings_file(config_dir, *, ini: bool = REDIRECTS_TO_INI) -> Path:
    """The file a child started by `python_argv` reads its settings from, for
    a fixture to write: Qt's `<dir>/<organization>/<application>` plus `.conf`
    for the native format on Linux, `.ini` for the ini format."""
    suffix = ".ini" if ini else ".conf"
    return Path(config_dir) / ORGANIZATION / f"{APPLICATION}{suffix}"
