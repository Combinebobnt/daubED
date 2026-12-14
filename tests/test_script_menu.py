"""The Scripts submenu, and running a script from the window: the rows and
their keys, consent, the guards, undo, thumbnails and the failure box.

Indexed fixtures put the transparent index at 5, not 0, so a blank written
as zeros would show up as a change rather than passing as transparent."""

from __future__ import annotations

import hashlib
import textwrap

import numpy as np
import pytest
from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAction, QLabel

from daubed import macro_store, scripting, session_log
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.macro import Macro, MacroStep
from daubed.ui import command_registry, main_window
from daubed.ui.main_window import (
    NO_SCRIPTS_TIP,
    SCRIPT_OUTPUT_LOG_LIMIT,
    SCRIPTS_DISABLED,
    STOP_RECORDING_FOR_SCRIPT,
)

TRANSPARENT = 5

#: The rows the Scripts submenu always ends with, after any script rows.
FIXED_LABELS = ["Open Scripts &Folder", "Python &Console..."]
NO_SCRIPTS_LABELS = ["No scripts found", *FIXED_LABELS]

#: Writes one pixel through `edit_pixels`, then runs an operation: two
#: recorded items that a successful run folds into one.
EDIT = """
with daub.edit_pixels() as pixels:
    pixels[0, 0] = 9
daub.run_operation("invert")
"""

#: `EDIT`, then a raise, so the run rolls both edits back.
FAIL = EDIT + 'raise RuntimeError("boom")\n'


def _palette() -> Palette:
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 1] = 255 - np.arange(16) * 16
    entries[:, 2] = (np.arange(16) * 37) % 256
    entries[:, 3] = 255
    entries[TRANSPARENT, 3] = 0
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


def _indexed(shift: int = 0) -> Document:
    pixels = ((np.arange(48).reshape(6, 8) + shift) % 16).astype(np.uint8)
    pixels[0, 0] = 1
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(),
    )


def _open(window, tmp_path, *stems):
    """Open an indexed PNG per stem; the last one ends up active."""
    for i, stem in enumerate(stems):
        path = tmp_path / f"{stem}.png"
        png_doc.save(_indexed(shift=i), path)
        assert window.load_path(path)
    return [_entry(window, stem) for stem in stems]


def _entry(window, stem):
    for entry in window._docset:
        if entry.path is not None and entry.path.stem == stem:
            return entry
    raise AssertionError(stem)


def _write(script_dir, name: str, source: str):
    script_dir.mkdir(parents=True, exist_ok=True)
    path = script_dir / f"{name}.py"
    # Bytes, not text: text mode writes `\r\n` on Windows, and consent hashes
    # the bytes on disk.
    path.write_bytes(textwrap.dedent(source).encode("utf-8"))
    return path


def _state(document):
    return (
        tuple(layer.pixels.tobytes() for layer in document.layers),
        document.palette.entries.tobytes(),
    )


def _labels(menu):
    return [action.text() for action in menu.actions() if not action.isSeparator()]


def _macros_menu(window):
    return window._macros_menu


def _consent(path) -> tuple[str, str]:
    return (str(path.resolve()), hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def open_window(qapp, tmp_path):
    """Builds `MainWindow`s over one settings file, as successive launches
    would, and disposes of every one it built."""
    from PyQt5.QtCore import QSettings

    from daubed.ui.main_window import MainWindow
    from daubed.ui.settings import WindowSettings
    from tests.qt_teardown import dispose

    ini = tmp_path / "daubED.ini"
    built = []

    def build(stored: dict | None = None):
        settings = WindowSettings(QSettings(str(ini), QSettings.IniFormat))
        if stored is not None:
            settings.keybinds = stored
        window = MainWindow(settings=settings)
        built.append(window)
        return window, settings

    yield build
    for window in built:
        window.close()
        dispose(qapp, window)


# The menu.


def test_the_scripts_submenu_is_last_with_a_placeholder_when_the_folder_is_empty(window):
    actions = _macros_menu(window).actions()
    assert actions[-1].menu() is window._scripts_menu
    assert actions[-1].text() == "&Scripts"
    assert _labels(window._scripts_menu) == NO_SCRIPTS_LABELS
    placeholder = window._scripts_menu.actions()[0]
    assert placeholder.isEnabled() is False
    assert placeholder.statusTip() == NO_SCRIPTS_TIP
    assert not any(cid.startswith("script-run-") for cid in window._actions)


# Control: reverted by putting `reload_macros` back on `menu.addAction`; the
# macro rows land after the submenu and this goes red.
def test_the_submenu_stays_last_after_two_menu_opens(window, macro_dir):
    menu = _macros_menu(window)
    menu.aboutToShow.emit()
    macro_store.save(Macro("flip", "Flip", (MacroStep("invert"),)), macro_dir)
    menu.aboutToShow.emit()

    assert _labels(menu) == [
        "&Record Macro", "&Transfer Steps from History...", "&Macros...", "Flip", "&Scripts"
    ]
    assert menu.actions()[-1].menu() is window._scripts_menu


def test_a_script_added_while_running_appears_when_the_submenu_opens(window, script_dir):
    _write(script_dir, "tidy", "pass\n")
    _write(script_dir, "_parked", "pass\n")
    assert "tidy" not in _labels(window._scripts_menu)

    window._scripts_menu.aboutToShow.emit()

    assert _labels(window._scripts_menu) == ["tidy", *FIXED_LABELS]
    assert window._actions["script-run-tidy"] is window._script_row_actions["tidy"]
    assert command_registry.by_id()["script-run-tidy"].label == "tidy"


def test_a_vanished_script_loses_its_row_action_and_registry_row(window, script_dir):
    path = _write(script_dir, "tidy", "pass\n")
    window.reload_scripts()
    path.unlink()
    window.reload_scripts()

    assert "script-run-tidy" not in window._actions
    assert "script-run-tidy" not in command_registry.by_id()
    assert _labels(window._scripts_menu) == NO_SCRIPTS_LABELS


def test_a_script_row_is_pinned_to_no_role(window, script_dir):
    _write(script_dir, "tidy", "pass\n")
    window.reload_scripts()
    assert window._script_row_actions["tidy"].menuRole() == QAction.NoRole


def test_open_scripts_folder_creates_it_and_opens_it(window, script_dir, monkeypatch):
    opened = []
    monkeypatch.setattr(
        main_window.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened.append(url) or True),
    )
    assert not script_dir.exists()

    window._actions["script-folder"].trigger()

    assert script_dir.is_dir()
    assert opened == [QUrl.fromLocalFile(str(script_dir))]


# Control: reverted by dropping the `reload_scripts` call from
# `_build_scripts_menu`; no row or key exists until the submenu opens, and
# this goes red.
def test_a_script_key_works_before_the_submenu_was_ever_opened(
    open_window, tmp_path, script_dir, script_consent_prompt
):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    _write(script_dir, "tidy", EDIT)
    window, _settings = open_window({"script-run-tidy": "F9"})
    (entry,) = _open(window, tmp_path, "a")
    before = _state(entry.document)
    script_consent_prompt.answer = True
    assert window._script_row_actions["tidy"].shortcut() == QKeySequence("F9")
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_F9)

    assert _state(entry.document) != before
    assert entry.document.history.undo_description == 'Script "tidy"'


def test_a_stored_script_key_that_clashes_is_left_off_and_reported(open_window, script_dir):
    _write(script_dir, "tidy", "pass\n")

    window, settings = open_window({"script-run-tidy": "Ctrl+S", "file-save": "Ctrl+S"})

    assert window._keybinds["script-run-tidy"] == ("", "")
    assert window._script_row_actions["tidy"].shortcut().isEmpty()
    assert settings.keybinds == {"script-run-tidy": "Ctrl+S", "file-save": "Ctrl+S"}
    assert window.status_message == (
        'Script "tidy" was left without its key Ctrl+S: Save already uses it'
    )


def _section_of_row(dialog, command_id: str) -> str:
    """The header the keybind editor drew above `command_id`'s row."""
    label = dialog._keybind_labels[command_id]
    grid = label.parentWidget().layout()
    row = grid.getItemPosition(grid.indexOf(label))[0]
    headers = {
        grid.getItemPosition(grid.indexOf(widget))[0]: widget.text()
        for widget in label.parentWidget().findChildren(QLabel)
        if widget.text().startswith("<b>") and grid.indexOf(widget) >= 0
    }
    return headers[max(at for at in headers if at < row)]


def test_the_keybind_editor_lists_a_script_in_its_own_section(window, script_dir):
    _write(script_dir, "tidy", "pass\n")
    window.reload_scripts()
    window.show_preferences()
    dialog = window._settings_dialog

    assert dialog._keybind_labels["script-run-tidy"].text() == "tidy"
    assert _section_of_row(dialog, "script-run-tidy") == "<b>Scripts</b>"
    assert _section_of_row(dialog, "script-folder") == "<b>Scripts</b>"
    assert _section_of_row(dialog, "macro-manage") == "<b>Macros</b>"

    dialog._keybind_edits["script-run-tidy"][0].setKeySequence(QKeySequence("F9"))
    assert window._script_row_actions["tidy"].shortcut() == QKeySequence("F9")


def test_open_preferences_gain_a_script_found_meanwhile(window, script_dir):
    window.show_preferences()
    dialog = window._settings_dialog
    assert "script-run-tidy" not in dialog._keybind_labels

    _write(script_dir, "tidy", "pass\n")
    window._scripts_menu.aboutToShow.emit()

    assert dialog._keybind_labels["script-run-tidy"].text() == "tidy"


# Consent.


def test_the_first_run_asks_and_no_runs_nothing(
    window, tmp_path, script_dir, script_consent_prompt
):
    path = _write(script_dir, "T", EDIT)
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    before = _state(entry.document)
    items = entry.document.history.undo_items()

    assert window.run_script("T") is None

    assert script_consent_prompt.asked == [(path,)]
    assert _state(entry.document) == before
    assert entry.document.history.undo_items() == items


def test_yes_runs_it_and_is_remembered_for_those_bytes(
    open_window, tmp_path, script_dir, script_consent_prompt
):
    path = _write(script_dir, "T", 'print("A")\n')
    window, settings = open_window()
    _open(window, tmp_path, "a")
    script_consent_prompt.answer = True

    outcome = window.run_script("T")

    assert outcome is not None and outcome.output == "A\n"
    assert settings.confirmed_scripts == {_consent(path)}
    script_consent_prompt.answer = False
    assert window.run_script("T").output == "A\n"
    assert len(script_consent_prompt.asked) == 1


# Control: reverted by keying consent on the resolved path alone; this and
# the same-bytes test below go red.
def test_an_edited_script_asks_again(open_window, tmp_path, script_dir, script_consent_prompt):
    path = _write(script_dir, "T", 'print("A")\n')
    window, _settings = open_window()
    _open(window, tmp_path, "a")
    script_consent_prompt.answer = True
    window.run_script("T")

    path.write_bytes(b'print("B")\n')
    script_consent_prompt.answer = False

    assert window.run_script("T") is None
    assert len(script_consent_prompt.asked) == 2


# Control: also reverted by reading the file again after the question; the
# rewritten bytes run and this goes red.
def test_the_bytes_that_run_are_the_bytes_that_were_asked_about(
    open_window, tmp_path, script_dir, monkeypatch
):
    """Rewritten while the question is up: what runs is what was read before
    asking, and the approval covers only that, so the new contents ask."""
    from daubed.ui import prompts

    path = _write(script_dir, "T", 'print("A")\n')
    window, settings = open_window()
    _open(window, tmp_path, "a")
    asked = []

    def swap_then_agree(_parent, shown):
        asked.append(shown)
        if len(asked) == 1:
            shown.write_bytes(b'print("B")\n')
            return True
        return False

    monkeypatch.setattr(prompts, "confirm_script", swap_then_agree)
    original = (str(path.resolve()), hashlib.sha256(b'print("A")\n').hexdigest())

    outcome = window.run_script("T")

    assert outcome.output == "A\n"
    assert settings.confirmed_scripts == {original}
    assert window.run_script("T") is None
    assert len(asked) == 2


# Guards.


def test_a_running_operation_blocks_a_run(window, tmp_path, script_dir, script_consent_prompt):
    _write(script_dir, "T", EDIT)
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    before = _state(entry.document)
    script_consent_prompt.answer = True
    window._operation_running = True
    try:
        assert window.run_script("T") is None
    finally:
        window._operation_running = False
    assert script_consent_prompt.asked == []
    assert _state(entry.document) == before


def test_addons_disabled_greys_the_rows_with_the_reason_and_refuses_a_run(
    window, tmp_path, script_dir, script_consent_prompt
):
    _write(script_dir, "T", EDIT)
    window.reload_scripts()
    _open(window, tmp_path, "a")
    row = window._script_row_actions["T"]
    assert row.isEnabled()

    window.addons_disabled = True

    assert row.isEnabled() is False
    assert row.statusTip() == SCRIPTS_DISABLED
    assert window.run_script("T") is None
    assert window.status_message == SCRIPTS_DISABLED
    assert script_consent_prompt.asked == []
    window.addons_disabled = False
    assert row.isEnabled()


def test_rows_grey_with_nothing_open_and_while_recording(window, tmp_path, script_dir):
    _write(script_dir, "T", EDIT)
    window.reload_scripts()
    row = window._script_row_actions["T"]
    assert row.isEnabled() is False
    assert row.statusTip() == "Open an image to run a script."

    _open(window, tmp_path, "a")
    assert row.isEnabled()
    window.start_macro_recording()
    assert row.isEnabled() is False
    assert row.statusTip() == STOP_RECORDING_FOR_SCRIPT


# Control: reverted by removing the `canvas.commit_tool()` call from
# `run_script`; the script sees the lifted hole and this goes red.
def test_a_live_tool_is_committed_before_the_run(
    window, tmp_path, script_dir, script_consent_prompt
):
    _write(script_dir, "T", "print(int(daub.document.layers[0].pixels[3, 4]))\n")
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    document = entry.document
    document.layers[0].pixels[3, 3] = 12
    commands.set_selection(document, Selection.from_rect(Rect(2, 2, 3, 3)))
    window._after_selection_change()
    window.select_tool("move")
    context = window.canvas.tool_context()
    window.canvas._stroking = True
    window.canvas.tool.on_press(context, 3, 3)
    window.canvas.tool.on_move(context, 4, 3)
    window.canvas._stroking = False
    assert window.canvas.tool_is_live
    script_consent_prompt.answer = True

    outcome = window.run_script("T")

    assert outcome.output == "12\n"
    assert not window.canvas.tool_is_live


# Undo, thumbnails and failure.


def test_a_run_is_one_undo_entry_and_undo_restores_it(
    window, tmp_path, script_dir, script_consent_prompt
):
    _write(script_dir, "T", EDIT)
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    before = _state(entry.document)
    items = len(entry.document.history.undo_items())
    script_consent_prompt.answer = True

    window._script_row_actions["T"].trigger()

    assert _state(entry.document) != before
    assert len(entry.document.history.undo_items()) == items + 1
    assert window._actions["edit-undo"].text() == '&Undo Script "T"'
    assert window.status_message == 'Script "T" changed 1 image'
    window.undo()
    assert _state(entry.document) == before


def test_a_run_logs_its_output_to_the_session_log(
    window, tmp_path, script_dir, script_consent_prompt
):
    _write(script_dir, "T", 'print("hello from T")\n')
    window.reload_scripts()
    _open(window, tmp_path, "a")
    script_consent_prompt.answer = True

    window.run_script("T")

    text = session_log.get_log_text()
    assert 'Script "T" ran, but changed nothing' in text
    assert "hello from T" in text


# Control: reverted by removing the `_refresh_script_thumbnails` call from
# `run_script`; the non-active cell keeps its old fingerprint and this goes red.
def test_a_non_active_thumbnail_follows_the_script(
    window, tmp_path, script_dir, script_consent_prompt
):
    from daubed.render.compositor import document_fingerprint

    _write(
        script_dir,
        "T",
        """
        for document in daub.documents:
            daub.run_operation("invert", document)
        """,
    )
    window.reload_scripts()
    other, active = _open(window, tmp_path, "a", "b")
    assert window._docset.active is active
    strip = window.document_strip
    strip.render_pending()
    box = strip._content.thumbnail_box
    before = document_fingerprint(other.document)
    assert strip._content._cache[other.uid][0] == (before, box)
    script_consent_prompt.answer = True

    window.run_script("T")
    strip.render_pending()

    after = document_fingerprint(other.document)
    assert after != before
    assert strip._content._cache[other.uid][0] == (after, box)


def test_a_failure_shows_one_box_and_leaves_the_image_unchanged(
    window, tmp_path, script_dir, script_consent_prompt, script_failure_prompt
):
    _write(script_dir, "T", FAIL)
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    before = _state(entry.document)
    items = entry.document.history.undo_items()
    script_consent_prompt.answer = True

    outcome = window.run_script("T")

    assert outcome.error and not outcome.ok
    assert _state(entry.document) == before
    assert entry.document.history.undo_items() == items
    assert len(script_failure_prompt.asked) == 1
    title, text, detail = script_failure_prompt.asked[0]
    assert title == "Script failed"
    assert text.startswith('Script "T" failed, nothing changed: ')
    assert "boom" in text and "RuntimeError" in detail
    assert window.status_message.startswith('Script "T" failed, nothing changed')


def test_a_cancel_rolls_back_without_a_box(
    window, tmp_path, script_dir, script_consent_prompt, script_failure_prompt, progress_dialog
):
    from daubed.core.progress import CancelAfter

    _write(script_dir, "T", EDIT + "daub.progress(1, 2)\n")
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    before = _state(entry.document)
    script_consent_prompt.answer = True
    progress_dialog.progress = CancelAfter(1)

    outcome = window.run_script("T")

    assert outcome.cancelled
    assert progress_dialog.opened == [(window, "Script: T")]
    assert _state(entry.document) == before
    assert script_failure_prompt.asked == []
    assert window.status_message == 'Script "T" was cancelled, nothing changed'


def test_an_incomplete_rollback_says_so_in_the_box_without_claiming_nothing_changed(
    window, tmp_path, script_dir, script_consent_prompt, script_failure_prompt
):
    """A tiny byte budget evicts the run-start mark, so the rollback cannot
    reach where the run began. Small layers: the budget is what is small."""
    _write(
        script_dir,
        "T",
        """
        for step in range(40):
            with daub.edit_pixels() as pixels:
                pixels[step % 6, :] = (step % 4) + 6
        raise RuntimeError("late")
        """,
    )
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    entry.document.history = HistoryStack(max_bytes=64)
    script_consent_prompt.answer = True

    outcome = window.run_script("T")

    assert outcome.incomplete == (entry.document,)
    assert len(script_failure_prompt.asked) == 1
    title, text, _detail = script_failure_prompt.asked[0]
    assert title == "Script failed"
    assert "nothing changed" not in text
    assert "Could not be fully rolled back: a.png" in text
    assert window.status_message == (
        'Script "T" failed: RuntimeError: late; a.png could not be fully rolled back'
    )


def test_long_output_keeps_its_tail_behind_a_marker(
    window, tmp_path, script_dir, script_consent_prompt
):
    _write(script_dir, "T", 'print("x" * 9000 + "END")\n')
    window.reload_scripts()
    _open(window, tmp_path, "a")
    script_consent_prompt.answer = True

    window.run_script("T")

    text = session_log.get_log_text()
    assert "(earlier output dropped)" in text
    logged = text.split("(earlier output dropped)\n", 1)[1]
    assert logged.startswith("x") and logged.rstrip().endswith("END")
    assert len(logged.rstrip()) == SCRIPT_OUTPUT_LOG_LIMIT


def test_a_window_with_no_settings_store_remembers_consent_for_the_session(
    window, tmp_path, script_dir, script_consent_prompt
):
    _write(script_dir, "T", 'print("A")\n')
    window.reload_scripts()
    _open(window, tmp_path, "a")
    assert window._settings is None
    script_consent_prompt.answer = True
    window.run_script("T")
    script_consent_prompt.answer = False

    assert window.run_script("T").output == "A\n"
    assert len(script_consent_prompt.asked) == 1


# Control: reverted by dropping `kind` from the clash-report key; the second
# report is swallowed as a repeat of the first and this goes red.
def test_a_macro_and_a_script_of_one_stem_each_report_their_own_clash(
    open_window, script_dir, macro_dir
):
    _write(script_dir, "flip", "pass\n")
    macro_store.save(Macro("flip", "Flip", (MacroStep("invert"),)), macro_dir)

    window, _settings = open_window({
        "script-run-flip": "Ctrl+S", "macro-run-flip": "Ctrl+S", "file-save": "Ctrl+S"
    })

    assert window._keybinds["script-run-flip"] == ("", "")
    assert window._keybinds["macro-run-flip"] == ("", "")
    assert window.status_message == (
        'Script "flip" was left without its key Ctrl+S: Save already uses it; '
        'Macro "Flip" was left without its key Ctrl+S: Save already uses it'
    )


# Control: reverted by dropping the `set_script_rows(())` reset before
# `resolve`; the first window's row keeps the stored key in the second
# window's table, its clash check is skipped and this goes red.
def test_a_second_window_still_checks_a_stored_script_key_for_a_clash(open_window, script_dir):
    _write(script_dir, "tidy", "pass\n")
    open_window()

    second, _settings = open_window({"script-run-tidy": "Ctrl+S", "file-save": "Ctrl+S"})

    assert second._keybinds["script-run-tidy"] == ("", "")
    assert second._script_row_actions["tidy"].shortcut().isEmpty()


# Control: reverted by dropping the `except BaseException` refresh from
# `run_script`; Edit keeps its pre-run label and this goes red.
def test_an_interrupt_escaping_the_run_still_refreshes_the_window(
    window, tmp_path, script_dir, script_consent_prompt, monkeypatch
):
    _write(script_dir, "T", "pass\n")
    window.reload_scripts()
    (entry,) = _open(window, tmp_path, "a")
    script_consent_prompt.answer = True
    before = window._actions["edit-undo"].text()

    def interrupted(_entry, _source, _context):
        commands.set_selection(entry.document, Selection.from_rect(Rect(1, 1, 2, 2)))
        raise KeyboardInterrupt

    monkeypatch.setattr(scripting, "run_script", interrupted)

    with pytest.raises(KeyboardInterrupt):
        window.run_script("T")

    assert window._operation_running is False
    assert before != '&Undo Select'
    assert window._actions["edit-undo"].text() == '&Undo Select'


# Control: reverted by dropping the `stop_playback()` call from `run_script`;
# this goes red.
def test_a_run_stops_playback_first(
    window, tmp_path, script_dir, script_consent_prompt, monkeypatch
):
    _write(script_dir, "T", "pass\n")
    window.reload_scripts()
    _open(window, tmp_path, "a")
    script_consent_prompt.answer = True
    order = []
    real_run = scripting.run_script
    monkeypatch.setattr(window, "stop_playback", lambda: order.append("stop"))
    monkeypatch.setattr(
        scripting,
        "run_script",
        lambda *args: order.append("run") or real_run(*args),
    )

    window.run_script("T")

    assert "stop" in order[: order.index("run")]
