"""Shared pytest fixtures, and the one piece of global setup Qt needs.

`QT_QPA_PLATFORM` is set at **module scope**, before anything imports PyQt5.
Qt chooses its platform plugin the first time the library is loaded, and the
choice is permanent for the process. If any test module imports PyQt5 before
this file runs, the platform is already chosen and every later failure looks
unrelated to the real cause: typically an abort inside Qt with no usable
traceback. conftest.py is imported before any test module, which is what makes
this the right place for it.

For the same reason the PyQt5 imports below live **inside the fixture bodies**,
not at the top of the file. A top-level `from PyQt5...` here would load Qt at
collection time for every run, including runs that touch no Qt at all.

The `qapp` fixture is deliberately **not** `autouse`. 230 tests predate any Qt
in this project and have no reason to pay for loading it; a test that needs a
QApplication asks for it by name.

**Thread caps, because the suite shares the machine with other work.** Each
xdist worker gets one BLAS thread and a tiled-kernel pool of 2 (the shipped
cap is 8), and the recomposite band pool and the resize band pool are capped
at 2 as well (both ship at 4). The BLAS variables only take effect in xdist
workers, which inherit them from the controller: in a `-n 0` run
pytest-randomly has already imported numpy before this file runs, so OpenBLAS
keeps its own default there. That is one debugging process, so it is left
alone. Measured with OpenBLAS's own `get_num_threads` inside a worker,
2026-09-29.
"""

import math
import os
import sys

# Before any PyQt5 import anywhere. See the module docstring.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# The offscreen platform reports 100 DPI on Linux and Windows unless told
# otherwise, and the widths and caps the suite pins were measured at 96.
os.environ.setdefault("QT_FONT_DPI", "96")

# Windows' offscreen platform finds no fonts by itself (it reads them from
# QT_QPA_FONTDIR), and with none every label measures as empty text.
# A value already set (CI points at the font the Linux gate uses) wins.
if sys.platform == "win32":
    os.environ.setdefault(
        "QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    )

# The suite shares the machine, so each xdist worker gets one BLAS thread;
# OpenBLAS reads this once at load, and xdist workers inherit it from here.
for _blas_threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_threads, "1")

# Before anything from daubed is imported: `perf_trace` reads both at import,
# and a value left in the developer's shell would record the whole suite.
os.environ.pop("DAUBED_PERF_TRACE", None)
os.environ.pop("DAUBED_PERF_TRACE_FILE", None)

import pytest  # noqa: E402

from daubed.core import bands as _bands  # noqa: E402
from daubed.ops import kernel as _kernel  # noqa: E402
from daubed.render import band_pool as _band_pool  # noqa: E402

#: The tiled-kernel pool's cap under test, for the same reason. 2, not 1, so
#: the default path still really runs on more than one thread.
TEST_KERNEL_MAX_WORKERS = 2
_kernel._MAX_WORKERS = TEST_KERNEL_MAX_WORKERS

#: The recomposite band pool's cap under test, for the same reason.
TEST_BAND_MAX_WORKERS = 2
_band_pool._MAX_WORKERS = TEST_BAND_MAX_WORKERS

#: The resize band pool's cap under test, for the same reason.
TEST_RESIZE_MAX_WORKERS = 2
_bands._MAX_WORKERS = TEST_RESIZE_MAX_WORKERS

#: Marks a test that shows a real QMessageBox. Qt 5.15.2, the last Qt the
#: Windows wheels ship, crashes the process doing that under the offscreen
#: platform, so those tests are deselected there (not skipped: dozens of skips
#: would bury the ones with reasons of their own). Every one runs on Linux.
REAL_MESSAGE_BOX = "real_message_box"


def message_boxes_crash_here() -> bool:
    return sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM") == "offscreen"


def pytest_collection_modifyitems(config, items):
    if not message_boxes_crash_here():
        return
    kept = [item for item in items if item.get_closest_marker(REAL_MESSAGE_BOX) is None]
    if len(kept) != len(items):
        config.hook.pytest_deselected(
            items=[item for item in items if item.get_closest_marker(REAL_MESSAGE_BOX)]
        )
        items[:] = kept


class _DiscardRecorder:
    """Stands in for the discard prompt, and remembers being asked.

    The counter is what lets "this path must not prompt" be a real assertion
    rather than "nothing blew up". Per-test, holding no state across tests,
    because `pytest-randomly` reorders every run.
    """

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.names = []

    def __call__(self, parent, name):
        self.calls += 1
        self.names.append(name)
        return self.answer


@pytest.fixture(autouse=True)
def prompt(monkeypatch):
    """Replace the discard prompt for every test. A process-safety net.

    Autouse, which this file otherwise avoids, because a modal that nothing
    answers does not fail a test under the offscreen platform: it aborts the
    pytest process, and a block-buffered run loses its output on the way down,
    so the whole run reads as "produced nothing" rather than as a failure.
    Dozens of `window.close()` calls across the suite reach `closeEvent`, many
    of them on windows holding edited documents, so leaving this to opt-in
    would mean one forgotten call takes down an unrelated run.

    **The default answer is `DISCARD`, not a raise.** Several of those closes
    happen in fixture teardown, which runs after the test's own `monkeypatch`
    is undone; a raising default would spray teardown errors across the suite
    instead of giving a clean signal. `DISCARD` is also exactly what the
    program did before there was a prompt, so no pre-existing test changes
    behaviour.

    The cost is that Qt loads once even in a run that touches no widget.
    Accepted deliberately: it is a one-time library import, and the failure it
    prevents is an aborted run with no diagnostic at all.
    """
    from daubed.ui import prompts

    recorder = _DiscardRecorder(prompts.Decision.DISCARD)
    monkeypatch.setattr(prompts, "confirm_discard", recorder)
    return recorder


class _DiscardManyRecorder:
    """Stands in for `confirm_discard_many`, and remembers being asked.

    Its own class rather than `_DiscardRecorder`: that one records a single
    `str` per call (`.names`), and this prompt takes a `list[str]`, so a
    shared class would either misname the attribute or overload its shape.
    `.name_lists` keeps the same "what was I asked" role `.names` plays for
    the single-file prompt, one entry per call rather than one per file.
    """

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.name_lists = []
        self.subjects = []

    def __call__(self, parent, names, *, subject="group"):
        self.calls += 1
        self.name_lists.append(list(names))
        self.subjects.append(subject)
        return self.answer


@pytest.fixture(autouse=True)
def discard_many_prompt(monkeypatch):
    """Replace the group discard prompt for every test, the same safety net
    `prompt` is for `confirm_discard`: an unanswered modal aborts the pytest
    process under the offscreen platform rather than failing a test, and
    this one lands in the same commit as `confirm_discard_many` itself for
    exactly that reason - a test written against the prompt before this
    fixture exists takes the whole run down looking like an unrelated
    segfault.

    Default DISCARD, matching `prompt`'s own default and for the same
    reason: several closes happen in fixture teardown, after a test's own
    `monkeypatch` has already been undone, and a raising default would spray
    teardown errors across the suite instead of giving a clean signal.
    """
    from daubed.ui import prompts

    recorder = _DiscardManyRecorder(prompts.Decision.DISCARD)
    monkeypatch.setattr(prompts, "confirm_discard_many", recorder)
    return recorder


class _SaveAllRecorder:
    """Stands in for `confirm_save_all`, and remembers being asked.

    `.item_lists` holds the `(name, asks_where)` pairs of each call, one list
    per call, so "asked once, about exactly these documents" is one
    comparison.
    """

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.item_lists = []

    def __call__(self, parent, items):
        self.calls += 1
        self.item_lists.append(list(items))
        return self.answer


@pytest.fixture(autouse=True)
def save_all_prompt(monkeypatch):
    """Replace the Save All confirmation for every test, the same safety net
    `prompt` is for `confirm_discard`: an unanswered modal aborts the pytest
    process under the offscreen platform rather than failing a test, and
    Save All is reached from several test files.

    Default True (save), which is what Save All did before it asked, so a
    test about what Save All writes reads the same as it did; a test about
    Cancel sets `.answer = False`.
    """
    from daubed.ui import prompts

    recorder = _SaveAllRecorder(True)
    monkeypatch.setattr(prompts, "confirm_save_all", recorder)
    return recorder


class _QuitManyRecorder:
    """Stands in for `confirm_quit_many` and `confirm_discard_all` together,
    since only the quit reaches either. `.name_lists` holds each summary's
    names; `.confirm_counts` each second-confirmation's count."""

    def __init__(self, choice, confirm):
        self.choice = choice
        self.confirm = confirm
        self.name_lists = []
        self.confirm_counts = []

    def quit_many(self, parent, names):
        self.name_lists.append(list(names))
        return self.choice

    def discard_all(self, parent, count):
        self.confirm_counts.append(count)
        return self.confirm


@pytest.fixture(autouse=True)
def quit_many_prompt(monkeypatch):
    """Replace the quit's several-images question and Discard All's second
    question for every test, the same safety net `prompt` is.

    Default Review Each, which falls through to the per-document prompts, so
    every quit test written before this question existed reads the same; the
    confirmation defaults to yes, matching `prompt`'s DISCARD.
    """
    from daubed.ui import prompts

    recorder = _QuitManyRecorder(prompts.QuitChoice.REVIEW, True)
    monkeypatch.setattr(prompts, "confirm_quit_many", recorder.quit_many)
    monkeypatch.setattr(prompts, "confirm_discard_all", recorder.discard_all)
    return recorder


class _CanvasFitRecorder:
    """Stands in for the canvas-fit prompt, and remembers being asked.

    Its own class rather than sharing `_DiscardRecorder`: the two prompts take
    a different argument shape (`confirm_discard` takes a name, this one takes
    two sizes), and `_DiscardRecorder.names` is specifically that name, not
    something this prompt has an equivalent of.
    """

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.counts = []

    def __call__(self, parent, doc_size, image_size, count=1):
        self.calls += 1
        self.counts.append(count)
        return self.answer


@pytest.fixture(autouse=True)
def canvas_fit_prompt(monkeypatch):
    """Replace the canvas-fit prompt for every test, the same safety net
    `prompt` is for `confirm_discard`: an unanswered modal aborts the pytest
    process under the offscreen platform rather than failing a test.

    Default KEEP, matching `choose_canvas_fit`'s own default: the answer that
    changes the document least.
    """
    from daubed.ui import prompts

    recorder = _CanvasFitRecorder(prompts.CanvasFit.KEEP)
    monkeypatch.setattr(prompts, "choose_canvas_fit", recorder)
    return recorder


class _DropDestinationRecorder:
    """Stands in for the drop-destination prompt, and remembers being asked.

    Its own class rather than sharing `_DiscardRecorder`: that one records a
    single name, and this prompt is asked once for a whole batch, so what it
    is handed is the list. `.batches` holds one entry per call, which is what
    "asked once for three files, not three times" is asserted against.
    """

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.batches = []

    def __call__(self, parent, names):
        self.calls += 1
        self.batches.append(list(names))
        return self.answer


@pytest.fixture(autouse=True)
def drop_destination_prompt(monkeypatch):
    """Replace the drop-destination prompt for every test, the same safety
    net `prompt` is for `confirm_discard`: an unanswered modal aborts the
    pytest process under the offscreen platform rather than failing a test.

    Default OPEN, matching today's drop behaviour without this dialog: the
    ten existing drop tests predate Import and must keep passing unchanged.
    """
    from daubed.ui import prompts

    recorder = _DropDestinationRecorder(prompts.Destination.OPEN)
    monkeypatch.setattr(prompts, "choose_drop_destination", recorder)
    return recorder


class _ProgressRecorder:
    """Stands in for `progress.open_progress`, and remembers being opened.

    Hands out `.progress` as the reporter, a `RecordingProgress` by default,
    so a test can swap in `CancelAfter(n)` to stand in for a Cancel press.
    `.opened` holds one `(parent, title)` per dialog that would have shown,
    and `.cancellable` its `cancellable` keyword, in the same order: a
    separate list so the many exact comparisons of `.opened` stay as they are.
    """

    def __init__(self):
        from daubed.core.progress import RecordingProgress

        self.progress = RecordingProgress()
        self.opened = []
        self.cancellable = []

    def __call__(self, parent, title, *, cancellable=True):
        import contextlib

        self.opened.append((parent, title))
        self.cancellable.append(cancellable)
        return contextlib.nullcontext(self.progress)


@pytest.fixture(autouse=True)
def progress_dialog(monkeypatch):
    """Replace the long-operation progress dialog for every test, the same
    safety net `prompt` is for `confirm_discard`: a `QProgressDialog` is an
    application-modal dialog, treated as the same abort-the-process hazard
    under the offscreen platform as an unanswered `QMessageBox`. It also
    keeps a cancellation test free of any event loop: a Cancel press is
    `CancelAfter` raising from `report`, not a click.
    """
    from daubed.ui import progress

    recorder = _ProgressRecorder()
    monkeypatch.setattr(progress, "open_progress", recorder)
    return recorder


@pytest.fixture(autouse=True)
def synchronous_preview_executor(monkeypatch):
    """Build every canvas's operation preview inside the paint that asks for
    it, so a test that sets a spec and renders sees the preview at once.

    Production builds it on a background thread, and a test that wanted the
    real one would otherwise have to pump the event loop until it landed. The
    threaded executor is tested explicitly, by injecting it into one canvas.
    """
    from daubed.ui import preview_worker

    monkeypatch.setattr(
        preview_worker, "default_executor", preview_worker.SynchronousPreviewExecutor
    )


@pytest.fixture(autouse=True)
def reset_shared_mode():
    """Put the selection tools' shared combine mode back after every test.

    Autouse and global, which `test_selection_tools.py` used to be able to
    keep to itself. `SelectionToolBase._combine_mode` is a **class** attribute
    (one value for all four tools, outliving every instance), and the
    window now applies a stored default to it at construction. So any test
    building a `MainWindow` against a settings store can leave it set, and the
    next test to read it inherits a mode nothing in its own file mentions.

    Global rather than copied into the two more files that can now reach it:
    that is the same order-independence requirement `pytest-randomly` is a
    dependency for, and a third copy would be the one that got forgotten.

    Imported inside the body for this file's usual reason: a top-level
    `daubed.tools` import would load numpy at collection time for runs that
    touch neither.
    """
    yield
    from daubed.tools.select import SelectionToolBase

    SelectionToolBase.reset_combine_mode()


@pytest.fixture(autouse=True)
def crash_dir(tmp_path, monkeypatch):
    """Point the crash dump directory at this test's own temp directory.

    Autouse, and not covered by the `qapp` fixture's `QSettings.setPath`
    backstop: `crash_dir()` deliberately answers without Qt, so it reads the
    environment rather than any QSettings path. Without this a test that
    reaches the hook writes dumps into the developer's real config directory.
    """
    path = tmp_path / "crashes"
    monkeypatch.setenv("DAUBED_CRASH_DIR", str(path))
    return path


@pytest.fixture(autouse=True)
def macro_dir(tmp_path, monkeypatch):
    """Point the macros directory at this test's own temp directory.

    Autouse for `crash_dir`'s reason: `macro_root()` answers from the
    environment, not from QSettings, so the `qapp` fixture's `setPath` backstop
    does not cover it, and a test that saves a macro would otherwise write into
    the developer's real data directory. Not created here, since the store
    creates it on first save and a test may want to see that happen.

    Also empties the command registry's macro rows afterwards: they are
    module state, so without this one test's macros would still be keybind
    rows in the next test, with no window action behind them.
    """
    from daubed.ui import command_registry

    path = tmp_path / "macros"
    monkeypatch.setenv("DAUBED_MACRO_PATH", str(path))
    yield path
    command_registry.set_macro_rows(())


@pytest.fixture(autouse=True)
def recipe_dir(tmp_path, monkeypatch):
    """Point the recolour recipes directory at this test's own temp
    directory, for `macro_dir`'s reason: a wizard that saves a recipe would
    otherwise write into the developer's real data directory. Not created
    here, so a test sees the first save create it."""
    from daubed.ui import command_registry

    path = tmp_path / "recolour-recipes"
    monkeypatch.setenv("DAUBED_RECIPE_PATH", str(path))
    yield path
    command_registry.set_recipe_rows(())


@pytest.fixture(autouse=True)
def preset_dir(tmp_path, monkeypatch):
    """Point the presets directory at this test's own temp directory, for
    `macro_dir`'s reason: a dialog that saves or imports a preset would
    otherwise write into the developer's real data directory. Not created
    here, so a test sees the first save create it."""
    path = tmp_path / "presets"
    monkeypatch.setenv("DAUBED_PRESET_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def theme_dir(tmp_path, monkeypatch):
    """Point the themes folder at this test's own temp directory, for
    `macro_dir`'s reason, and empty the imported themes afterwards: they live
    in a module-level registry. Through `sys.modules`, since a test need not
    have imported it, and not in `reset_theme`, which returns early when no palette was
    ever captured. Not created here, so a test sees the first import create
    it."""
    path = tmp_path / "themes"
    monkeypatch.setenv("DAUBED_THEME_PATH", str(path))
    yield path
    themes = sys.modules.get("daubed.ui.themes")
    if themes is not None:
        themes.set_user_themes(())


@pytest.fixture(autouse=True)
def settings_backup_dir(tmp_path, monkeypatch):
    """Point the settings-import backups at this test's own temp directory,
    for `macro_dir`'s reason: no test may write into the real data folder.
    Not created here, so a test sees the first backup create it."""
    path = tmp_path / "settings-backups"
    monkeypatch.setenv("DAUBED_SETTINGS_BACKUP_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def script_dir(tmp_path, monkeypatch):
    """Point the scripts folder at this test's own temp directory, and empty
    the command registry's script rows afterwards: `macro_dir`'s two reasons.
    Without it every window would list the developer's real scripts. Not
    created here, so a test sees Open Scripts Folder create it."""
    from daubed.ui import command_registry

    path = tmp_path / "scripts"
    monkeypatch.setenv("DAUBED_SCRIPT_PATH", str(path))
    yield path
    command_registry.set_script_rows(())


@pytest.fixture(autouse=True)
def script_consent_prompt(monkeypatch):
    """Replace "Run script?", a `QMessageBox`, for every test. Default False,
    so no script runs unless a test says yes; `.asked` holds `(path,)` per
    question."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(False)
    monkeypatch.setattr(prompts, "confirm_script", recorder)
    return recorder


@pytest.fixture(autouse=True)
def script_failure_prompt(monkeypatch):
    """Replace the OK-only script failure box, a `QMessageBox`, for every
    test. `.asked` holds `(title, text, detail)` per box shown."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "show_script_failure", recorder)
    return recorder


class _MacroTitleRecorder:
    """Stands in for the stop-recording title prompt, and remembers being
    asked. `.counts` holds the step count each call was shown, `.keywords`
    the `default` and `text` it was offered, one dict per call."""

    def __init__(self, answer):
        self.answer = answer
        self.counts = []
        self.keywords = []

    @property
    def calls(self) -> int:
        return len(self.counts)

    def __call__(self, parent, step_count, **kwargs):
        self.counts.append(step_count)
        self.keywords.append(kwargs)
        return self.answer


@pytest.fixture(autouse=True)
def macro_title_prompt(monkeypatch):
    """Replace the macro title prompt for every test, `prompt`'s safety net
    for a `QInputDialog`: unanswered under offscreen, it aborts the process.

    **The default answer is None, a cancel**, so a stop reached by a test that
    did not ask for one saves nothing. A test that wants a save sets `.answer`.
    """
    from daubed.ui import prompts

    recorder = _MacroTitleRecorder(None)
    monkeypatch.setattr(prompts, "ask_macro_title", recorder)
    return recorder


@pytest.fixture(autouse=True)
def macro_replace_prompt(monkeypatch):
    """Replace the "macro name in use" question, a `QMessageBox`, for every
    test. Default None, a cancel, so no macro is overwritten unless a test
    asks; `.asked` holds `(title,)` per call."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "ask_macro_replace", recorder)
    return recorder


@pytest.fixture(autouse=True)
def macro_title_taken_box(monkeypatch):
    """Replace the OK-only box a refused rename shows, a `QMessageBox`, for
    every test. `.asked` holds `(title,)` per box shown."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "show_macro_title_taken", recorder)
    return recorder


@pytest.fixture(autouse=True)
def zoom_level_prompt(monkeypatch):
    """Replace Zoom To's dialog, a `QInputDialog`, for every test: a click on
    the status bar's zoom readout reaches it from anywhere. Default
    `("", False)`, a cancel, so the zoom stays put unless a test sets
    `.answer`; `.asked` holds `(items, current)` per call."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(("", False))
    monkeypatch.setattr(prompts, "ask_zoom_level", recorder)
    return recorder


@pytest.fixture(autouse=True)
def pixel_aspect_prompt(monkeypatch):
    """Replace View > Pixel Aspect > Custom...'s dialog, a modal `QDialog`,
    for every test. Default None, a cancel, so the shape stays put unless a
    test sets `.answer` to a `Fraction`; `.asked` holds `(current,)` per call."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "ask_pixel_aspect", recorder)
    return recorder


class _AnswerRecorder:
    """Stands in for a one-question prompt: answers `.answer` and keeps the
    arguments after `parent` from every call in `.asked`, and its keywords
    in `.keywords`, one dict per call (a separate list so the many exact
    comparisons of `.asked` stay as they are)."""

    def __init__(self, answer):
        self.answer = answer
        self.asked = []
        self.keywords = []

    def __call__(self, parent, *args, **kwargs):
        self.asked.append(args)
        self.keywords.append(kwargs)
        return self.answer


@pytest.fixture(autouse=True)
def svg_size_prompt(monkeypatch):
    """Replace the SVG size prompt; default Cancel, as for the macro title.
    `.asked` holds `(path, info)` per call; a test wanting an open sets
    `.answer` to an `SvgSize`."""
    from daubed.ui import svg_size_dialog

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(svg_size_dialog, "ask_svg_size", recorder)
    return recorder


@pytest.fixture(autouse=True)
def art_tile_prompt(monkeypatch):
    """Replace the Build Engine tile picker; default Cancel. `.asked` holds
    `(path, art, data)` per call; a test wanting an open sets `.answer` to a
    global tile number."""
    from daubed.ui import art_tile_dialog

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(art_tile_dialog, "ask_art_tile", recorder)
    return recorder


@pytest.fixture(autouse=True)
def selection_run_prompt(monkeypatch):
    """Replace the batch confirmation; default Cancel, with explicit test opt-in."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "ask_selection_run", recorder)
    return recorder


@pytest.fixture(autouse=True)
def save_refusal_prompt(monkeypatch):
    """Replace the OK-only "Cannot save as" box, a `QMessageBox`, for every
    test. It asks nothing, so the recorder's answer is unused; `.asked` holds
    `(title, text)` per box shown."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "show_save_refusal", recorder)
    return recorder


@pytest.fixture(autouse=True)
def macro_rename_prompt(monkeypatch):
    """Replace the manager's rename prompt, a `QInputDialog`, for every test.
    Default None, a cancel, so nothing is renamed unless a test asks."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(None)
    monkeypatch.setattr(prompts, "ask_macro_rename", recorder)
    return recorder


@pytest.fixture(autouse=True)
def macro_delete_prompt(monkeypatch):
    """Replace the manager's delete confirmation, a `QMessageBox`, for every
    test. Default False, so no file is deleted unless a test asks."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(False)
    monkeypatch.setattr(prompts, "confirm_delete_macro", recorder)
    return recorder


@pytest.fixture(autouse=True)
def wizard_undo_prompt(monkeypatch):
    """Replace the Recolour Wizard's Undo-over-edits question, a
    `QMessageBox`, for every test. Default False, so nothing is undone over
    hand edits unless a test asks."""
    from daubed.ui import prompts

    recorder = _AnswerRecorder(False)
    monkeypatch.setattr(prompts, "confirm_undo_over_edits", recorder)
    return recorder


@pytest.fixture(autouse=True)
def preset_prompts(monkeypatch):
    """Replace every prompt the dialog's preset row can raise, for every
    test: each is a `QMessageBox`, `QInputDialog`, `QFileDialog` or the
    desktop's file manager. Each answers "no" or Cancel unless a test sets
    `.answer`; `.asked` keeps what each was shown."""
    from types import SimpleNamespace

    from daubed.ui import preset_row

    recorders = SimpleNamespace(
        name=_AnswerRecorder(None),
        replace=_AnswerRecorder(False),
        delete=_AnswerRecorder(False),
        conflict=_AnswerRecorder(preset_row.CANCEL),
        files=_AnswerRecorder([]),
        summary=_AnswerRecorder(None),
        error=_AnswerRecorder(None),
    )
    opened = []
    for attribute, recorder in (
        ("ask_preset_name", recorders.name),
        ("confirm_replace", recorders.replace),
        ("confirm_delete", recorders.delete),
        ("ask_import_conflict", recorders.conflict),
        ("choose_import_files", recorders.files),
        ("show_import_summary", recorders.summary),
        ("show_error", recorders.error),
    ):
        monkeypatch.setattr(preset_row, attribute, recorder)
    monkeypatch.setattr(preset_row, "open_folder", lambda path: opened.append(path) or True)
    recorders.opened = opened
    return recorders


@pytest.fixture(autouse=True)
def theme_prompts(monkeypatch):
    """Replace every prompt the Theme section can raise, for every test: each
    is a `QFileDialog`, a `QMessageBox` or the theme editor, and an unpatched
    box aborts the offscreen run. Each answers Cancel unless a test sets
    `.answer`; the editor's answer is the `ThemeFile` it returns."""
    from types import SimpleNamespace

    from daubed.ui import settings_dialog

    recorders = SimpleNamespace(
        import_file=_AnswerRecorder(""),
        export_path=_AnswerRecorder(""),
        ask_import=_AnswerRecorder(False),
        remove=_AnswerRecorder(False),
        edit=_AnswerRecorder(None),
        replace=_AnswerRecorder(False),
        error=_AnswerRecorder(None),
    )
    recorders.real = {
        name: getattr(settings_dialog, name)
        for name in (
            "ask_theme_import",
            "confirm_remove",
            "confirm_replace_theme",
            "show_error",
        )
    }
    for attribute, recorder in (
        ("choose_import_file", recorders.import_file),
        ("choose_export_path", recorders.export_path),
        ("ask_theme_import", recorders.ask_import),
        ("confirm_remove", recorders.remove),
        ("edit_theme", recorders.edit),
        ("confirm_replace_theme", recorders.replace),
        ("show_error", recorders.error),
    ):
        monkeypatch.setattr(settings_dialog, attribute, recorder)
    return recorders


@pytest.fixture(autouse=True)
def settings_file_prompts(monkeypatch):
    """Replace every prompt the Settings file section can raise, for
    `theme_prompts`' reason: file dialogs, the import summary (a `QDialog`
    whose `exec_` would wait forever offscreen) and an OK-only box. Each
    answers Cancel unless a test sets `.answer`; the summary's answer is the
    set of sections to import. `.real` holds the unpatched functions."""
    from types import SimpleNamespace

    from daubed.ui import settings_dialog

    recorders = SimpleNamespace(
        import_file=_AnswerRecorder(""),
        export_path=_AnswerRecorder(""),
        summary=_AnswerRecorder(None),
        error=_AnswerRecorder(None),
    )
    recorders.real = {
        name: getattr(settings_dialog, name)
        for name in ("ask_settings_import", "show_settings_error")
    }
    for attribute, recorder in (
        ("choose_settings_import_file", recorders.import_file),
        ("choose_settings_export_path", recorders.export_path),
        ("ask_settings_import", recorders.summary),
        ("show_settings_error", recorders.error),
    ):
        monkeypatch.setattr(settings_dialog, attribute, recorder)
    return recorders


class _ResetRecorder:
    """Stands in for `confirm_bulk_reset`: answers `.answer` and keeps
    `(parent, title, text)` per call in `.asked`. `.during`, if set, is
    called before answering, so a test can look at the state while the
    question is still open."""

    def __init__(self, real):
        self.answer = False
        self.asked = []
        self.during = None
        self.real = real

    def __call__(self, parent, title, text):
        self.asked.append((parent, title, text))
        if self.during is not None:
            self.during()
        return self.answer


@pytest.fixture(autouse=True)
def reset_prompt(monkeypatch):
    """Replace the Reset All confirmation, a `QMessageBox`, for every test.
    It answers no unless a test sets `.answer = True`, so a test that means
    to reset says so; `.real` is the unpatched function."""
    from daubed.ui import settings_dialog

    recorder = _ResetRecorder(settings_dialog.confirm_bulk_reset)
    monkeypatch.setattr(settings_dialog, "confirm_bulk_reset", recorder)
    return recorder


@pytest.fixture(autouse=True)
def favourite_prompts(monkeypatch):
    """Replace the favourites' four questions, each a `QMessageBox`, for
    every test: replacing the collection on Load, clearing it, saving in a
    lossy format, and overwriting a file whose extension was added after the
    dialog. Each answers no unless a test sets `.answer = True`."""
    from types import SimpleNamespace

    from daubed.ui import prompts

    recorders = SimpleNamespace(
        replace=_AnswerRecorder(False),
        clear=_AnswerRecorder(False),
        losses=_AnswerRecorder(False),
        overwrite=_AnswerRecorder(False),
    )
    monkeypatch.setattr(prompts, "confirm_replace_favourites", recorders.replace)
    monkeypatch.setattr(prompts, "confirm_clear_favourites", recorders.clear)
    monkeypatch.setattr(prompts, "confirm_favourite_save_losses", recorders.losses)
    monkeypatch.setattr(prompts, "confirm_overwrite", recorders.overwrite)
    return recorders


@pytest.fixture(autouse=True)
def no_unpatched_colour_dialog(monkeypatch):
    """Fail a test that reaches `ColourDialog.exec_` without patching it.

    An unpatched modal blocks the offscreen run until `pytest.ini`'s timeout
    rather than failing, so this answers Cancel and fails the test at
    teardown instead. A test that means to drive the dialog patches
    `exec_` (or `ask_colour`/`ask_colour_hsv`) itself, over this.
    """
    from daubed.ui import colour_dialog

    reached = []

    def refuse(dialog):
        reached.append(dialog.windowTitle())
        return 0

    monkeypatch.setattr(colour_dialog.ColourDialog, "exec_", refuse)
    yield
    if reached:
        pytest.fail(f"an unpatched ColourDialog.exec_ was reached: {reached}")


@pytest.fixture(autouse=True)
def clear_session_log():
    """Empty the session log before every test.

    Both of its stores are process-global, and the header store never evicts,
    so without this a test reads whatever lines an alphabetically-earlier
    module left behind. Under `pytest-randomly` that is a different set of
    lines every run, which is the same order-independence requirement
    `reset_theme_state` exists for.
    """
    from daubed import session_log

    session_log.clear()
    yield


@pytest.fixture
def register_addon_tool():
    """File stub tools in the live tool registry, and drop them afterwards.

    Here rather than in one test module because three of them need the same
    thing: what an addon does to the panel, to the keybind table and to the
    window are separate questions with the same setup.

    **The teardown is mandatory rather than tidy.** A stub left behind
    outlives the test that registered it, turns up in an unrelated module's
    exact-equality assertion, and under the randomised order this suite runs
    in that is a failure nobody can reproduce from the report. Not autouse:
    `reset_addons` on every test would hide a leak from a test that registers
    without asking for this. `no_leaked_addons` fails that test instead.
    """
    from daubed.tools import TOOL_REGISTRY, Tool

    def register(
        name: str = "demo_addon",
        title: str = "Demo",
        status_tip: str = "A stub tool an addon filed after the seal.",
        **attributes,
    ):
        cls = type(
            f"Stub_{name}",
            (Tool,),
            {"name": name, "title": title, "status_tip": status_tip, **attributes},
        )
        TOOL_REGISTRY.register(cls)
        return cls

    yield register
    TOOL_REGISTRY.reset_addons()


@pytest.fixture
def register_addon_operation():
    """File stub operations in the live operation registry, and drop them
    afterwards. `register_addon_tool`'s sibling, same reason: a stub left
    behind outlives the test that registered it.
    """
    from daubed.ops import MENU_ADJUSTMENTS, OPERATION_REGISTRY, Operation

    def register(
        name: str = "demo_addon",
        title: str = "Demo",
        status_tip: str = "A stub operation an addon filed after the seal.",
        menu: str = MENU_ADJUSTMENTS,
        category: str = "",
        icon: str = "",
        **attributes,
    ):
        cls = type(
            f"Stub_{name}",
            (Operation,),
            {
                "name": name,
                "title": title,
                "status_tip": status_tip,
                "menu": menu,
                "category": category,
                "icon": icon,
                "apply": lambda self, document, values: False,
                **attributes,
            },
        )
        OPERATION_REGISTRY.register(cls)
        return cls

    yield register
    OPERATION_REGISTRY.reset_addons()


@pytest.fixture(autouse=True)
def no_leaked_addons():
    """Fail a test that ends with an addon tool, operation or window hook
    still registered, then drop it.

    The two fixtures above clean up after themselves, but a test that files
    a stub some other way does not, and the stub then turns up in a later
    test's menu or submenu comparison on the same worker, only under some
    orders. This names the leaking test instead, and resetting first keeps
    the rest of the run clean either way. Autouse fixtures tear down last, so
    a fixture's own reset has already run by the time this looks.
    """
    yield
    # Addons menu rows belong to whichever window added them, which is gone by
    # now, so they are dropped rather than reported.
    rows = sys.modules.get("daubed.ui.command_registry")
    if rows is not None:
        rows.set_addon_rows(())
    leaked = []
    registries = (
        ("daubed.ops", "OPERATION_REGISTRY"),
        ("daubed.tools", "TOOL_REGISTRY"),
        ("daubed.hooks", "WINDOW_HOOKS"),
    )
    for module, registry in registries:
        loaded = sys.modules.get(module)
        if loaded is None:
            continue
        found = getattr(loaded, registry)
        if found.addon_names():
            leaked.append(f"{registry}: {', '.join(found.addon_names())}")
            found.reset_addons()
    if leaked:
        pytest.fail(
            f"the test ended with addon entries still registered ({'; '.join(leaked)}): "
            "register through `register_addon_tool`/`register_addon_operation`, "
            "or call `reset_addons()` before returning",
            pytrace=False,
        )


@pytest.fixture
def write_png_icon(tmp_path):
    """Write a PNG an addon could name as its icon, returning its path.

    `header_only=True` writes just the 24 bytes the icon check reads, which is
    how a file *declaring* 100000x100000 is built without a pixel of it ever
    existing: refusing it must not cost what it declares, and neither may
    building it. Otherwise a real, decodable RGBA image of that size.
    """
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    def write(name="icon.png", width=16, height=16, header_only=False):
        path = tmp_path / name
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
        if header_only:
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr[:8])
            return path
        rows = b"".join(b"\x00" + b"\x80\x40\x20\xff" * width for _ in range(height))
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b"")
        )
        return path

    return write


@pytest.fixture(autouse=True)
def reset_theme_state():
    """Undo a palette override after every test.

    Theme state lives on the session-wide `QApplication` the whole suite
    shares, so a test that switches away from the desktop palette and does
    not clean up leaves every test after it themed, and `apply_palette`
    stopped being idempotent the moment it took a theme name. Autouse
    because the leak comes from tests that never call it themselves, the
    same reason `prompt` above is autouse.

    Guarded on `sys.modules`, not on importing `PyQt5.QtWidgets` directly:
    the ~230 tests that predate any Qt here still do not pay to load it.
    **`.get(...) is None` rather than `not in`**: `test_headless_import.py`
    blocks PyQt5 by setting `sys.modules["PyQt5.QtWidgets"] = None`, which
    makes the key present but the module absent. An `in` check alone reads
    that as "already imported" and the `import` below then raises, since
    `None` in `sys.modules` is Python's own way of saying a module is
    forbidden. Found by running the suite under `-p no:randomly`, exactly
    the isolation-order risk this fixture exists to guard against.

    **A raw `qapp.setPalette` is invisible to `reset_theme`**, which restores
    only what `apply_palette` captured. So the palette is snapshotted first,
    and a test that ends with it changed anyway is failed by name, the same
    way `no_held_mouse_button` names its leaker. Such a leak once turned
    every later stylesheet `palette(window)` saturated blue, and the failure
    landed on an unrelated greyed-button test under some orders only. The
    snapshot is taken after every wider-scoped fixture, so none of those may
    change the app palette, or this fails an innocent test.
    """
    before = None
    if sys.modules.get("PyQt5.QtWidgets") is not None:
        from PyQt5.QtGui import QPalette
        from PyQt5.QtWidgets import QApplication

        if QApplication.instance() is not None:
            before = QPalette(QApplication.instance().palette())
    yield
    if sys.modules.get("PyQt5.QtWidgets") is None:
        return
    from PyQt5.QtWidgets import QApplication

    from daubed.ui.theme import _DEFAULT_PALETTE_PROPERTY, reset_theme

    app = QApplication.instance()
    if app is None:
        return
    reset_theme(app)
    if before is None or app.palette() == before:
        return
    # Restored before failing, so the rest of the run measures the real thing.
    app.setProperty(_DEFAULT_PALETTE_PROPERTY, before)
    reset_theme(app)
    pytest.fail(
        "the test left a palette on the shared QApplication that reset_theme "
        "cannot undo: set _DEFAULT_PALETTE_PROPERTY before a raw setPalette, "
        "or go through apply_palette"
    )


@pytest.fixture(autouse=True)
def synchronous_layer_thumbnails(monkeypatch):
    """Give the Layers panel an unlimited thumbnail budget per turn.

    The same reason as the pool caps above: a loaded worker must not change
    which path a test takes, and with the shipped budget a slow render would
    leave rows pending that a test reads straight after `set_document`. Not
    a module-scope import like those caps, because the panel imports PyQt5;
    guarded on `sys.modules` the way `reset_theme_state` is. Tests of the
    deferral patch the budget back down themselves.
    """
    panel = sys.modules.get("daubed.ui.layers_panel")
    if panel is None and "PyQt5.QtWidgets" in sys.modules:
        # Qt is already in, so a test that imports the panel lazily is pinned too.
        import daubed.ui.layers_panel as panel
    if panel is not None:
        monkeypatch.setattr(panel, "THUMBNAIL_TICK_BUDGET_MS", math.inf)


@pytest.fixture(autouse=True)
def reset_icon_provider():
    """Put the module-default icon provider back after every test.

    `icons._provider` is process-wide module state, exactly like the palette
    the fixture above guards, and a test that installs a stub and then raises
    leaves the whole rest of the run on that stub: every window built after it
    would report no icons and fall back to a text-only toolbar, which reads as
    the icon set not being wired rather than as a leaked fixture. Cheap enough
    to be unconditional, and guarded on `sys.modules` for the same reason
    `reset_theme_state` is.
    """
    yield
    if sys.modules.get("PyQt5.QtWidgets") is None:
        return
    from daubed.ui import icons

    icons.set_provider(icons.DrawnIconProvider())


@pytest.fixture(autouse=True)
def reset_remembered_curve_channel():
    """Forget the curve editor's remembered channel after every test.

    It is module state that outlives every editor on purpose, so the next
    one opens where the last left off. Left alone, a test that picks Green
    decides which channel an unrelated test's editor opens on, under some
    orders only. Skipped when the module was never imported.
    """
    yield
    module = sys.modules.get("daubed.ui.option_fields")
    if module is not None:
        module.reset_remembered_channel()


@pytest.fixture(autouse=True)
def flush_deferred_deletes(reset_theme_state):
    """Run every deletion a test posted with `deleteLater`, after the test.

    Nothing in this suite runs an event loop, so an inline `deleteLater()`
    never takes effect on its own, and hundreds of tests end that way. Each
    abandoned widget stays in `allWidgets()`, where every later `apply_theme`
    repolishes it. Autouse so a new test cannot forget it, and guarded on
    `sys.modules` for the same reason `reset_theme_state` is.

    **Also destroys every unparented top-level the test built and dropped
    without disposing**, snapshotting before the test so a widget a wider
    fixture owns survives. A dropped widget held in a reference cycle is
    otherwise freed by whichever cyclic GC pass comes next, and one inside a
    palette dispatch segfaulted a worker. Requests `reset_theme_state` so it
    tears down first, before `reset_theme` dispatches over the leftovers:
    autouse fixtures otherwise set up alphabetically, which put this one
    outside it.
    """
    before = None
    if sys.modules.get("PyQt5.QtWidgets") is not None:
        from PyQt5.QtWidgets import QApplication

        from tests.qt_teardown import top_level_addresses

        app = QApplication.instance()
        if app is not None:
            before = top_level_addresses(app)
    yield
    if sys.modules.get("PyQt5.QtWidgets") is None:
        return
    from PyQt5.QtWidgets import QApplication

    from tests.qt_teardown import dispose_leaked_top_levels, flush_deferred_deletes

    app = QApplication.instance()
    if app is None:
        return
    if before is None:
        flush_deferred_deletes(app)
    else:
        dispose_leaked_top_levels(app, before)


@pytest.fixture(autouse=True)
def no_held_mouse_button():
    """Fail a test that ends with a mouse button still held, then release it.

    A `QTest.mousePress` with no matching release leaves the button in
    `QApplication.mouseButtons()` for the rest of the process, and under the
    offscreen platform every later `QTest.mouseMove` then arrives as a drag.
    The failure lands on whichever hover test happens to run next, far from
    the cause and only under some orders, so this names the leaking test
    instead. Releasing first keeps the rest of the run clean either way.
    Guarded on `sys.modules` for the same reason `reset_theme_state` is.
    """
    yield
    if sys.modules.get("PyQt5.QtWidgets") is None:
        return
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QWidget

    if QApplication.instance() is None:
        return
    held = int(QApplication.mouseButtons())
    if not held:
        return
    # Any widget will do: the held state is application-wide, not per widget.
    target = QWidget()
    for button in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
        if held & int(button):
            QTest.mouseRelease(target, button, Qt.NoModifier, QPoint(0, 0))
    target.deleteLater()
    pytest.fail(
        f"the test ended with mouse buttons {held:#x} still held: release every "
        "QTest.mousePress, or later pointer moves arrive as drags"
    )


@pytest.fixture(autouse=True)
def no_held_keyboard_modifier(flush_deferred_deletes):
    """Clear any keyboard modifier a test's simulated input left set.

    A QTest key or click carrying Alt or Ctrl leaves `keyboardModifiers()` set
    after the test, and `paste_selection` reads the live modifiers to pick its
    combine mode: a leaked Alt makes the next paste a Subtract onto nothing,
    which leaves no selection at all, under some test orders only. Unlike a
    held mouse button this does not fail the test, since ending on a modified
    key is legitimate test content; the stale state is the harness's to clear.
    Requests `flush_deferred_deletes` so it tears down first and its
    throwaway widget is destroyed in the same test. Guarded on `sys.modules`
    for the same reason `reset_theme_state` is.
    """
    yield
    if sys.modules.get("PyQt5.QtWidgets") is None:
        return
    from PyQt5.QtWidgets import QApplication

    from tests.qt_teardown import release_held_modifiers

    app = QApplication.instance()
    if app is not None:
        release_held_modifiers(app)


@pytest.fixture(autouse=True)
def perf_trace_left_off():
    """Fail a test that ends with perf trace recording on, then reset it.

    The recorder is module state, and a test that leaves it on makes every
    later test in the worker pay for recording and write lines nobody reads,
    under some orders only. Reset either way, the gc hook removed with it,
    so the rest of the run starts clean.
    """
    yield
    from daubed import perf_trace

    left_on = perf_trace.is_enabled()
    perf_trace.reset()
    perf_trace.enable(False)
    perf_trace.set_gc_hook(False)
    if left_on:
        pytest.fail("the test left perf trace recording on: call perf_trace.enable(False)")


@pytest.fixture(scope="session")
def qapp(tmp_path_factory):
    """The process-wide QApplication.

    Session-scoped because Qt permits exactly one QApplication per process and
    does not reliably survive tearing one down and building another. Widgets
    are cheap; the application object is not, and it is not disposable.

    The `setPath` redirect is a **backstop, not the mechanism**. Settings reach
    the window by injection, so a test that wants persistence supplies its own
    file; this only catches a default-constructed QSettings somewhere it should
    not be. It matters because the real config directory is not writable in
    every environment this runs in, and because process-global static state
    shared across a session is exactly how one test's saved layout leaks into
    the next.

    On Windows the default format is made the ini one so the redirect catches
    anything there too: the native format is the registry, which no path
    reaches. Elsewhere it stays native, the `.conf` file users have.
    """
    from PyQt5.QtCore import QSettings, Qt
    from PyQt5.QtWidgets import QApplication

    if sys.platform == "win32":
        QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(
        QSettings.IniFormat,
        QSettings.UserScope,
        str(tmp_path_factory.mktemp("qsettings")),
    )

    # Must precede construction: Qt reads these attributes when the
    # application is created and ignores them afterwards.
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    existing = QApplication.instance()
    if existing is not None:
        yield existing
        return

    app = QApplication([])
    yield app
    # No app.quit()/deleteLater() here on purpose: the process is exiting
    # anyway, and tearing Qt down at interpreter shutdown is a known source of
    # spurious segfaults that would look like a test failure.


@pytest.fixture
def window(qapp, prompt, quit_many_prompt):
    """A fresh `MainWindow`, closed and actually destroyed at teardown.

    A file needing a different window (shown, or with its own settings)
    defines its own `window`, which shadows this one; it still ends with
    `qt_teardown.dispose`, for the reason that function gives.
    """
    from daubed.ui import prompts
    from daubed.ui.main_window import MainWindow
    from tests.qt_teardown import dispose

    win = MainWindow()
    yield win
    # A test that left the recorder answering CANCEL would otherwise have its
    # window refuse to close here: `closeEvent` is guarded, so teardown would
    # queue `deleteLater` on a widget that is still open and still holds a
    # document.
    prompt.answer = prompts.Decision.DISCARD
    quit_many_prompt.choice = prompts.QuitChoice.REVIEW
    win.close()
    dispose(qapp, win)
