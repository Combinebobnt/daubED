"""Settings files through the window: the setters an import drives, the
embedded theme, the backup, and what is left when a step fails. The format,
validation and planning are `test_settings_transfer.py`'s."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import QApplication

from daubed import theme_store
from daubed.core.favourites import FavouriteColours
from daubed.ui import settings as settings_module
from daubed.ui import settings_transfer as transfer
from daubed.ui import themes
from daubed.ui.main_window import MainWindow
from daubed.ui.settings import WindowSettings
from daubed.ui.settings_transfer import PREFERENCES
from tests.qt_teardown import dispose
from tests.test_settings_transfer import PREFERENCE_SAMPLES


@pytest.fixture
def make_window(qapp, tmp_path):
    built = []

    def make(name: str = "a") -> MainWindow:
        backend = QSettings(str(tmp_path / f"{name}.ini"), QSettings.IniFormat)
        window = MainWindow(settings=WindowSettings(backend))
        built.append(window)
        return window

    yield make
    for window in built:
        window.close()
        dispose(qapp, window)


def _snapshot(window) -> dict:
    backend = window._settings.backend
    return {key: backend.value(key) for key in backend.allKeys()}


def _export(window, tmp_path, name: str = "out.daubed-settings.json") -> Path:
    path = tmp_path / name
    window.export_settings(path)
    return path


def _import(window, path, sections=None) -> Path:
    plan = window.plan_settings_import(transfer.read(path), sections)
    return window.import_settings(plan)


def _write(tmp_path, name: str = "in.daubed-settings.json", **sections) -> Path:
    document = {"format": transfer.FORMAT, "version": transfer.VERSION, **sections}
    path = tmp_path / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


BLUE_FIRE = theme_store.ThemeFile(
    name="Blue Fire",
    stem="",
    path=Path(),
    colours={"window": "#203040", "text": "#f0f0f0"},
    canvas={"backdrop": "#101828"},
)


#: Each row outside Preferences, set through the window as the dialog would.
WINDOW_SAMPLES = {
    "defaults": lambda w: w.set_tool_option_default("brush", "size", 15),
    "selection_mode": lambda w: w.set_default_selection_mode("union"),
    "startup_tool": lambda w: w.set_startup_tool("fill"),
    "show_view_tools": lambda w: w.set_show_view_tools(True),
    "tool_size_step": lambda w: w.set_tool_size_step(9),
    "shift_resize_aspect": lambda w: w.set_shift_resize_aspect("current"),
    "keys": lambda w: w.set_keybind("edit-undo", 0, "Ctrl+Alt+U"),
    # Not Ctrl+Alt+Z, which Undo Across Images ships on.
    "secondary_keybinds": lambda w: w.set_keybind("edit-undo", 1, "Ctrl+Alt+Y"),
    "wheel": lambda w: w.set_wheel_binding("ctrl", "scroll-horizontal"),
    "constrain": lambda w: w.set_constrain_modifier("ctrl"),
    "favourites": lambda w: w.set_favourite_colours(
        FavouriteColours.from_json_ready(["#ff0000ff", "#00ff0080"])
    ),
}

#: How each row outside Preferences reads back from a store.
STORE_READS = {
    "defaults": lambda st: st.tool_defaults,
    "selection_mode": lambda st: st.default_selection_mode,
    "startup_tool": lambda st: st.startup_tool,
    "show_view_tools": lambda st: st.show_view_tools,
    "tool_size_step": lambda st: st.tool_size_step,
    "shift_resize_aspect": lambda st: st.shift_resize_aspect,
    "keys": lambda st: st.keybinds,
    "wheel": lambda st: st.wheel_bindings,
    "constrain": lambda st: st.constrain_modifier,
    "favourites": lambda st: st.favourite_colours,
}


def test_every_row_round_trips_from_one_window_to_another(make_window, tmp_path):
    """One window with every row away from its default, exported and
    imported whole into a fresh one. One test looping over the rows rather
    than one per row, since each case builds two windows; every row that
    fails is listed. The embedded theme has its own test below."""
    a = make_window("a")
    for row in transfer.PREFERENCES_TABLE:
        row.apply(a, PREFERENCE_SAMPLES[row.name])
    for table in (transfer.TOOLS_TABLE, transfer.BINDINGS_TABLE, transfer.FAVOURITES_TABLE):
        for row in table:
            WINDOW_SAMPLES[row.name](a)
    path = _export(a, tmp_path)
    b = make_window("b")
    _import(b, path)
    failed = []
    for row in transfer.PREFERENCES_TABLE:
        if row.read_from(b._settings) != PREFERENCE_SAMPLES[row.name]:
            failed.append(row.name)
    for name, read in STORE_READS.items():
        if read(b._settings) != read(a._settings):
            failed.append(name)
    assert failed == []
    # Applied live, not only stored: the one row whose effect is a rebuild.
    assert b.options_strip.wrap is PREFERENCE_SAMPLES["wrap_tool_options"]
    # The view's on/off and its shape arrive as two rows, and both show.
    assert b._aspect_action.isChecked() is PREFERENCE_SAMPLES["aspect_corrected_view"]
    assert str(b.canvas.pixel_aspect) == PREFERENCE_SAMPLES["pixel_aspect"]


def test_an_imported_theme_travels_embedded_and_installs_where_none_exists(
    make_window, tmp_path, monkeypatch
):
    a = make_window("a")
    a.install_user_theme(BLUE_FIRE)
    path = _export(a, tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert "window_theme" not in document[PREFERENCES]
    assert document["theme"]["name"] == "Blue Fire"

    monkeypatch.setenv(theme_store.ENV_THEME_PATH, str(tmp_path / "themes-b"))
    themes.load_user_themes()
    b = make_window("b")
    assert themes.read_folder()[0] == []
    _import(b, path)
    installed = b.active_user_theme()
    assert (installed.name, installed.colours, installed.canvas) == (
        "Blue Fire",
        BLUE_FIRE.colours,
        BLUE_FIRE.canvas,
    )
    assert installed.path.parent == tmp_path / "themes-b"
    assert QApplication.instance().palette().window().color().name() == "#203040"


def test_an_imported_theme_replaces_a_same_named_one_and_backs_its_file_up(
    make_window, tmp_path, settings_backup_dir
):
    b = make_window("b")
    old = theme_store.save(
        replace(BLUE_FIRE, colours={"window": "#ff0000"}), theme_store.theme_root(), known=[]
    )
    old_bytes = old.path.read_bytes()
    themes.load_user_themes()
    path = _write(tmp_path, preferences={}, theme=theme_store.to_document(BLUE_FIRE))
    plan = b.plan_settings_import(transfer.read(path))
    assert plan.theme_replaces
    assert "replaces" in plan.sections[PREFERENCES].changes[0].new
    backup = b.import_settings(plan)
    assert theme_store.read(old.path).colours == BLUE_FIRE.colours
    copies = [p for p in settings_backup_dir.iterdir() if p.name.endswith(f".{old.stem}.json")]
    assert [p.name.split(".")[0] for p in copies] == [backup.name.split(".")[0]]
    assert copies[0].read_bytes() == old_bytes


# ----------------------------------------------------------------------
# Live effect
# ----------------------------------------------------------------------


def test_an_import_takes_effect_in_the_running_window(make_window, tmp_path, monkeypatch):
    b = make_window("b")
    b.select_tool("brush")
    brush = b._tools["brush"]
    forgotten = []
    monkeypatch.setattr(brush, "forget_rerun", lambda: forgotten.append(True))
    path = _write(
        tmp_path,
        preferences={
            "window_theme": "dark",
            "selection_shade_colour": "#ff8000",
            "toolbar_label_mode": "icons-only",
        },
        tools={"defaults": {"brush": {"size": 15}}},
        bindings={"keys": {"edit-undo": "Ctrl+Alt+U"}, "wheel": {"plain": "zoom"}},
    )
    _import(b, path)
    dark = themes.DARK.palette().window().color().rgb()
    assert QApplication.instance().palette().window().color().rgb() == dark
    assert b._actions["edit-undo"].shortcut() == QKeySequence("Ctrl+Alt+U")
    assert b.canvas.wheel_bindings["plain"] == "zoom"
    assert brush.option("size") == 15 and forgotten
    assert b.canvas.shade_colour.rgb() == QColor("#ff8000").rgb()
    checked = [mode for mode, action in b._label_mode_actions.items() if action.isChecked()]
    assert checked == ["icons-only"]


def test_tool_replace_leaves_session_values_and_unchanged_scalars_alone(
    make_window, tmp_path
):
    b = make_window("b")
    b.select_tool("brush")
    brush = b._tools["brush"]
    brush.set_option("hardness", 10)
    backend = b._settings.backend
    for key in (settings_module.KEY_STARTUP_TOOL, settings_module.KEY_DEFAULT_SELECTION_MODE):
        assert not backend.contains(key)
    _import(b, _write(tmp_path, tools={"defaults": {"brush": {"size": 15}}}))
    assert brush.option("hardness") == 10
    assert brush.option("size") == 15
    for key in (settings_module.KEY_STARTUP_TOOL, settings_module.KEY_DEFAULT_SELECTION_MODE):
        assert not backend.contains(key)


def test_an_older_export_with_text_antialias_previews_and_applies_smooth(
    make_window, tmp_path
):
    """The file's defaults go through the store's migration before they are
    checked, so the old name is neither refused nor dropped. Revert: drop the
    migration from `_tool_defaults` (red: a problem, and Hard stays)."""
    b = make_window("b")
    b.select_tool("text")
    file = transfer.read(_write(tmp_path, tools={"defaults": {"text": {"antialias": True}}}))
    assert file.problems == ()
    plan = b.plan_settings_import(file)
    keys = [change.key for section in plan.sections.values() for change in section.changes]
    assert ("text", "rendering") in keys
    b.import_settings(plan)
    assert b._tools["text"].option("rendering") == "smooth"
    assert b._settings.tool_defaults == {"text": {"rendering": "smooth"}}


def test_store_only_entries_survive_the_setters_that_follow(make_window, tmp_path):
    b = make_window("b")
    path = _write(
        tmp_path,
        tools={"defaults": {"gone_tool": {"width": 1}, "brush": {"size": 15}}},
        bindings={"keys": {"macro-run-gone": "Ctrl+Alt+7", "edit-undo": "Ctrl+Alt+U"}},
    )
    _import(b, path)
    assert b._settings.keybinds == {
        "macro-run-gone": "Ctrl+Alt+7",
        "edit-undo": "Ctrl+Alt+U",
    }
    assert b._settings.tool_defaults == {"gone_tool": {"width": 1}, "brush": {"size": 15}}


# ----------------------------------------------------------------------
# Backups
# ----------------------------------------------------------------------


def test_the_backup_is_written_first_and_imports_back_to_the_old_state(
    make_window, tmp_path, monkeypatch, settings_backup_dir
):
    b = make_window("b")
    b.set_onion_preference("opacity", 70)
    b.set_keybind("edit-undo", 0, "Ctrl+Alt+U")
    before = transfer.export_document(b._settings)
    seen = []
    real = transfer.apply_change

    def watch(window, change):
        seen.append(sorted(p.name for p in settings_backup_dir.iterdir()))
        real(window, change)

    monkeypatch.setattr(transfer, "apply_change", watch)
    backup = _import(b, _write(tmp_path, preferences={}, bindings={}))
    assert seen and all(names == [backup.name] for names in seen)
    assert json.loads(backup.read_text(encoding="utf-8")) == before
    assert b._settings.onion_opacity == settings_module.DEFAULT_ONION_OPACITY
    _import(b, backup)
    assert transfer.export_document(b._settings) == before


def test_two_imports_in_one_second_get_distinct_backups(
    make_window, tmp_path, monkeypatch
):
    monkeypatch.setattr(transfer, "_timestamp", lambda: "20261105-120000")
    b = make_window("b")
    path = _write(tmp_path, preferences={})
    first, second = _import(b, path), _import(b, path)
    assert first != second and first.exists() and second.exists()


def test_the_backup_folder_keeps_the_newest_five_and_their_theme_copies(
    make_window, tmp_path, monkeypatch, settings_backup_dir
):
    stamps = iter(f"20261105-1200{n:02d}" for n in range(10))
    monkeypatch.setattr(transfer, "_timestamp", lambda: next(stamps))
    theme_file = tmp_path / "blue-fire.json"
    theme_file.write_text("{}")
    b = make_window("b")
    path = _write(tmp_path, preferences={})
    backups, copies = [], []
    for _ in range(7):
        backups.append(_import(b, path))
        copies.append(transfer.backup_theme(backups[-1], theme_file))
    kept = sorted(p.name for p in settings_backup_dir.iterdir())
    # The sixth and seventh backups each pruned the oldest, and its copy.
    assert kept == sorted(p.name for p in backups[2:] + copies[2:])
    assert copies[1].name == f"{backups[1].name.split('.')[0]}.blue-fire.json"


def test_a_backup_written_after_the_clock_stepped_back_is_kept(tmp_path, monkeypatch):
    """Names rank by local-time stamp, so a backup written after the clock
    stepped back sorts oldest; it must survive its own pruning all the same."""
    root = tmp_path / "backups"
    root.mkdir()
    future = [
        root / f"{transfer.BACKUP_PREFIX}20300101-0000{n:02d}-1{transfer.EXPORT_SUFFIX}"
        for n in range(transfer.BACKUP_KEEP)
    ]
    for path in future:
        path.write_text("{}")
    monkeypatch.setattr(transfer, "_timestamp", lambda: "20261105-120000")
    written = transfer.write_backup({"format": transfer.FORMAT}, root)
    assert written.exists()
    survivors = sorted(p for p in root.iterdir())
    assert len(survivors) == transfer.BACKUP_KEEP
    assert future[0] not in survivors


# ----------------------------------------------------------------------
# Failures
# ----------------------------------------------------------------------


def _setter_spy(monkeypatch):
    calls = []
    real = transfer.apply_change
    monkeypatch.setattr(
        transfer, "apply_change", lambda w, c: (calls.append(c.key), real(w, c))
    )
    return calls


def test_a_backup_that_cannot_be_written_changes_nothing(
    make_window, tmp_path, monkeypatch, settings_backup_dir
):
    settings_backup_dir.write_text("a file where the folder should be")
    b = make_window("b")
    b.set_onion_preference("opacity", 70)
    calls = _setter_spy(monkeypatch)
    before = _snapshot(b)
    path = _write(tmp_path, preferences={}, theme=theme_store.to_document(BLUE_FIRE))
    with pytest.raises(OSError):
        _import(b, path)
    assert calls == []
    assert _snapshot(b) == before
    assert themes.read_folder()[0] == []


def test_a_theme_that_cannot_be_installed_changes_nothing(
    make_window, tmp_path, monkeypatch, theme_dir
):
    theme_dir.write_text("a file where the folder should be")
    b = make_window("b")
    b.set_onion_preference("opacity", 70)
    calls = _setter_spy(monkeypatch)
    before = _snapshot(b)
    path = _write(tmp_path, preferences={}, theme=theme_store.to_document(BLUE_FIRE))
    with pytest.raises(OSError):
        _import(b, path)
    assert calls == []
    assert _snapshot(b) == before


def test_a_setter_failing_part_way_names_the_backup_and_flushes(
    make_window, tmp_path, monkeypatch
):
    b = make_window("b")

    def broken(*_args):
        raise RuntimeError("setter broke")

    monkeypatch.setattr(b, "set_keybind", broken)
    path = _write(
        tmp_path,
        preferences={"onion_wrap": True},
        bindings={"keys": {"edit-undo": "Ctrl+Alt+U"}},
    )
    with pytest.raises(transfer.SettingsImportPartial) as partial:
        _import(b, path)
    assert partial.value.backup.exists()
    # A byte copy under another name: a second QSettings on the same path
    # answers from Qt's shared cache, not from what reached the disk.
    copy = tmp_path / "partial-copy.ini"
    copy.write_bytes(Path(b._settings.file_name).read_bytes())
    on_disk = WindowSettings(QSettings(str(copy), QSettings.IniFormat))
    assert on_disk.onion_wrap is True


def test_a_failed_export_leaves_the_existing_file_intact(make_window, tmp_path, monkeypatch):
    b = make_window("b")
    path = tmp_path / "out.daubed-settings.json"
    path.write_bytes(b"previous export")

    def die(*_args, **_kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(OSError):
        b.export_settings(path)
    assert path.read_bytes() == b"previous export"
