"""`tests/isolated_child.py`: the ini redirect Windows children run through,
driven here on any platform, since it is the only check of that branch a
Linux run can make."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from PyQt5.QtCore import QSettings

from daubed.ui.settings import WindowSettings
from tests import isolated_child
from tests.test_app import CONFIRM_SOURCE, ROOT


def test_a_redirected_child_stores_its_settings_in_the_ini_the_fixtures_write(tmp_path):
    """Seeded through the app's own `WindowSettings.for_app()`, so the file
    that appears is the one a fixture must write for the same child to read."""
    addon = tmp_path / "addon.py"
    addon.write_text("x = 1\n")
    config = tmp_path / "config"
    done = subprocess.run(
        isolated_child.ini_redirected_argv(config, "-c", CONFIRM_SOURCE, str(addon)),
        cwd=str(ROOT),
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen", XDG_CONFIG_HOME=str(tmp_path / "xdg")),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    ini = isolated_child.settings_file(config, ini=True)
    assert ini == config / "daubED" / "daubED.ini"
    # Read back through Qt, which escapes a Windows path's backslashes on disk.
    stored = WindowSettings(QSettings(str(ini), QSettings.IniFormat)).confirmed_addons
    assert {path for path, _ in stored} == {str(addon.resolve())}
    assert not (tmp_path / "xdg").exists()


def test_a_redirected_module_gets_its_own_arguments(tmp_path):
    data = tmp_path / "data.json"
    data.write_text('{"a": 1}')
    done = subprocess.run(
        isolated_child.ini_redirected_argv(tmp_path / "config", "-m", "json.tool", str(data)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"a": 1}


def test_a_redirected_source_sees_the_argv_python_c_gives_it(tmp_path):
    source = "import sys, json; print(json.dumps([__name__, *sys.argv]))"
    done = subprocess.run(
        isolated_child.ini_redirected_argv(tmp_path / "config", "-c", source, "a", "b"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["__main__", "-c", "a", "b"]


def test_a_child_with_no_config_directory_is_refused():
    with pytest.raises(KeyError):
        isolated_child.python_argv({}, "-m", "daubed.app")


def test_the_native_child_runs_as_it_always_did(tmp_path):
    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    argv = isolated_child.python_argv(env, "-m", "daubed.app", "x")
    if isolated_child.REDIRECTS_TO_INI:
        assert argv == isolated_child.ini_redirected_argv(tmp_path, "-m", "daubed.app", "x")
    else:
        assert argv == [sys.executable, "-m", "daubed.app", "x"]
