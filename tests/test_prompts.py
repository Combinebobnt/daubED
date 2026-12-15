"""The discard prompt's button-to-`Decision` mapping.

Held at module scope before any fixture runs, because `conftest.py` replaces
`prompts.confirm_discard` for every test in the suite. These tests are the one
place that wants the real function, so they capture it at import time rather
than fighting the patch.
"""

import pytest
from PyQt5.QtGui import QFontMetrics
from PyQt5.QtWidgets import QLabel, QMessageBox

from daubed.core.geometry import Size
from daubed.ui import prompts

confirm_discard = prompts.confirm_discard
confirm_delete_macro = prompts.confirm_delete_macro
ask_selection_run = prompts.ask_selection_run
ask_macro_title = prompts.ask_macro_title
ask_macro_replace = prompts.ask_macro_replace
show_macro_title_taken = prompts.show_macro_title_taken
ask_zoom_level = prompts.ask_zoom_level

#: The test shows a real `QMessageBox`, which Qt's offscreen platform cannot
#: do on Windows without crashing, so `conftest.py` deselects it there.
SHOWS_A_BOX = pytest.mark.real_message_box


def _shown(*cases):
    """Parametrize cases, each marked `SHOWS_A_BOX` but `unanswered`, the one
    case that returns before the box is shown."""
    marked = []
    for case in cases:
        values = case if isinstance(case, tuple) else (case,)
        shown = values[0] != "unanswered"
        marked.append(pytest.param(*values, marks=SHOWS_A_BOX) if shown else case)
    return marked


@pytest.mark.parametrize(
    "button, expected",
    [
        (QMessageBox.Save, prompts.Decision.SAVE),
        (QMessageBox.Discard, prompts.Decision.DISCARD),
        (QMessageBox.Cancel, prompts.Decision.CANCEL),
    ],
)
def test_each_button_maps_to_its_decision(monkeypatch, button, expected):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: button)
    assert confirm_discard(None, "sprite.png") is expected


def test_dismissing_the_prompt_cancels_rather_than_discarding(monkeypatch):
    """Esc, or the window manager's close box, must not destroy the document.

    `QMessageBox.question` returns the escape button when the dialog is
    dismissed that way. Anything other than CANCEL here means walking away
    from the prompt throws the work out.
    """
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Escape)
    assert confirm_discard(None, "sprite.png") is prompts.Decision.CANCEL


def test_an_unexpected_answer_cancels(monkeypatch):
    """The mapping is allow-list, not deny-list.

    Only Save and Discard proceed; every other return value is the safe
    answer, so a Qt version returning something unforeseen cannot silently
    become "discard it".
    """
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.NoButton)
    assert confirm_discard(None, "sprite.png") is prompts.Decision.CANCEL


def test_the_prompt_names_the_document_and_offers_three_ways_out(monkeypatch):
    """The name in the text, and Save as the default button.

    A prompt that does not say which file it means is a prompt a user with two
    windows open cannot answer, and a default of Discard would make a stray
    Return destructive.
    """
    seen = {}

    def record(parent, title, text, buttons, default):
        seen.update(text=text, buttons=buttons, default=default)
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "question", record)
    confirm_discard(None, "sprite.png")

    assert "sprite.png" in seen["text"]
    assert seen["default"] == QMessageBox.Save
    for button in (QMessageBox.Save, QMessageBox.Discard, QMessageBox.Cancel):
        assert seen["buttons"] & button


def test_the_suite_wide_recorder_stands_in_for_the_real_prompt(prompt):
    """The autouse fixture is what stops an unanswered modal aborting pytest.

    Asserted rather than assumed: if the patch ever stops being installed, the
    failure mode is a run that dies with no output at all, which reads as
    "tests produced nothing" rather than as a broken fixture.
    """
    assert prompts.confirm_discard is not confirm_discard
    assert prompts.confirm_discard(None, "sprite.png") is prompts.Decision.DISCARD
    assert prompt.calls == 1
    assert prompt.names == ["sprite.png"]


# ---------------------------------------------------------------------------
# show_save_refusal
# ---------------------------------------------------------------------------


show_save_refusal = prompts.show_save_refusal


def test_the_save_refusal_box_offers_ok_and_nothing_else(monkeypatch):
    """No Save button: the codec has already said it cannot write this."""
    seen = {}

    def record(parent, title, text, buttons, default):
        seen.update(title=title, text=text, buttons=buttons, default=default)
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "warning", record)
    show_save_refusal(None, "Cannot save as Doom picture", "sprite.lmp was not saved.")

    assert seen["title"] == "Cannot save as Doom picture"
    assert seen["text"] == "sprite.lmp was not saved."
    assert seen["buttons"] == QMessageBox.Ok
    assert seen["default"] == QMessageBox.Ok


def test_the_suite_wide_save_refusal_recorder_stands_in(save_refusal_prompt):
    assert prompts.show_save_refusal is not show_save_refusal
    prompts.show_save_refusal(None, "title", "text")
    assert save_refusal_prompt.asked == [("title", "text")]


# ---------------------------------------------------------------------------
# confirm_discard_many
# ---------------------------------------------------------------------------

confirm_discard_many = prompts.confirm_discard_many


@pytest.mark.parametrize(
    "button, expected",
    [
        (QMessageBox.SaveAll, prompts.Decision.SAVE),
        (QMessageBox.Discard, prompts.Decision.DISCARD),
        (QMessageBox.Cancel, prompts.Decision.CANCEL),
    ],
)
def test_confirm_discard_many_each_button_maps_to_its_decision(
    qapp, monkeypatch, button, expected
):
    # `qapp`, unused by name: `confirm_discard_many` builds a real
    # `QMessageBox` instance (unlike `confirm_discard`'s `.question()`
    # convenience, which is patched away entirely and never touches Qt), so
    # merely constructing it needs a live `QApplication` first, or PyQt5
    # aborts the process rather than raising.
    monkeypatch.setattr(QMessageBox, "exec_", lambda self: button)
    assert confirm_discard_many(None, ["a.png"]) is expected


def test_confirm_discard_many_an_unexpected_answer_cancels(qapp, monkeypatch):
    """The mapping is allow-list, not deny-list, the same as `confirm_discard`:
    only SaveAll and Discard proceed, and any other return value, escape
    button or not, is the safe answer.
    """
    monkeypatch.setattr(QMessageBox, "exec_", lambda self: QMessageBox.NoButton)
    assert confirm_discard_many(None, ["a.png"]) is prompts.Decision.CANCEL


def test_confirm_discard_many_names_the_count_and_lists_the_files(qapp, monkeypatch):
    seen = {}

    def record(self):
        seen["text"] = self.text()
        seen["informative"] = self.informativeText()
        seen["buttons"] = self.standardButtons()
        seen["default"] = self.standardButton(self.defaultButton())
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", record)
    confirm_discard_many(None, ["a.png", "b.png", "c.png"])

    assert seen["text"] == "3 files in this group have unsaved changes."
    for name in ("a.png", "b.png", "c.png"):
        assert name in seen["informative"]
    assert seen["default"] == QMessageBox.SaveAll
    for button in (QMessageBox.SaveAll, QMessageBox.Discard, QMessageBox.Cancel):
        assert seen["buttons"] & button


@pytest.mark.parametrize("count, verb", [(1, "has"), (2, "have")])
def test_confirm_discard_many_names_the_selected_images(qapp, monkeypatch, count, verb):
    def answer(box):
        assert box.text() == f"{count} of the selected images {verb} unsaved changes."
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", answer)
    confirm_discard_many(None, [f"{i}.png" for i in range(count)], subject="selected")


def test_confirm_discard_many_caps_the_list_at_ten(qapp, monkeypatch):
    """A group of forty dirty files must not grow the dialog past the screen:
    only the first ten are named, with a count of the rest."""
    seen = {}

    def record(self):
        seen["informative"] = self.informativeText()
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", record)
    names = [f"file{n}.png" for n in range(15)]
    confirm_discard_many(None, names)

    for name in names[:10]:
        assert name in seen["informative"]
    for name in names[10:]:
        assert name not in seen["informative"]
    assert "5 more" in seen["informative"]


def test_the_suite_wide_discard_many_recorder_stands_in_for_the_real_prompt(
    discard_many_prompt,
):
    """The autouse fixture is what stops an unanswered modal aborting pytest,
    landing in the same commit as `confirm_discard_many` itself."""
    assert prompts.confirm_discard_many is not confirm_discard_many
    assert (
        prompts.confirm_discard_many(None, ["a.png", "b.png"])
        is prompts.Decision.DISCARD
    )
    assert discard_many_prompt.calls == 1
    assert discard_many_prompt.name_lists == [["a.png", "b.png"]]


confirm_save_all = prompts.confirm_save_all


@pytest.mark.parametrize(
    "answer, expected",
    [
        (QMessageBox.SaveAll, True),
        (QMessageBox.Cancel, False),
        (QMessageBox.NoButton, False),
        (QMessageBox.Discard, False),
    ],
)
def test_confirm_save_all_only_save_all_proceeds(qapp, monkeypatch, answer, expected):
    monkeypatch.setattr(QMessageBox, "exec_", lambda self: answer)
    assert confirm_save_all(None, [("a.png", False)]) is expected


def test_confirm_save_all_lists_each_document_and_marks_the_ones_it_asks_about(
    qapp, monkeypatch
):
    seen = {}

    def record(self):
        seen["title"] = self.windowTitle()
        seen["text"] = self.text()
        seen["informative"] = self.informativeText()
        seen["detailed"] = self.detailedText()
        seen["buttons"] = self.standardButtons()
        seen["default"] = self.standardButton(self.defaultButton())
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", record)
    confirm_save_all(None, [("a.png", False), ("Untitled", True), ("c.png", False)])

    assert seen["title"] == "Save All"
    assert seen["text"] == "Save 3 changed images?"
    assert seen["informative"].splitlines() == [
        "a.png",
        "Untitled (asks where to save it)",
        "c.png",
    ]
    assert seen["detailed"] == ""
    assert seen["buttons"] == QMessageBox.SaveAll | QMessageBox.Cancel
    assert seen["default"] == QMessageBox.SaveAll


def test_confirm_save_all_speaks_of_one_image_in_the_singular(qapp, monkeypatch):
    seen = {}

    def record(self):
        seen["text"] = self.text()
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", record)
    confirm_save_all(None, [("a.png", False)])

    assert seen["text"] == "Save 1 changed image?"


def test_confirm_save_all_caps_the_list_and_keeps_the_rest_in_the_details(
    qapp, monkeypatch
):
    """Long enough to need the cap: ten named in the dialog, a count of the
    rest, and every one of them in the details pane so none is hidden."""
    seen = {}

    def record(self):
        seen["informative"] = self.informativeText()
        seen["detailed"] = self.detailedText()
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", record)
    names = [f"file{n}.png" for n in range(15)]
    confirm_save_all(None, [(name, False) for name in names])

    shown = seen["informative"].splitlines()
    assert shown[:10] == names[:10]
    assert shown[10:] == ["...and 5 more"]
    assert seen["detailed"].splitlines() == names


def test_confirm_save_all_shows_a_markup_name_first_in_the_list_as_typed(
    qapp, monkeypatch
):
    """A render fact: with `<b>new</b>.png` first, Qt's automatic format takes
    the whole list for rich text, drops the tags and joins every name on one
    line, so the label lays out shorter than one line per name."""
    from PyQt5.QtCore import Qt

    seen = {}

    def record(self):
        label = self.findChild(QLabel, "qt_msgbox_informativelabel")
        seen["text"] = label.text()
        seen["format"] = label.textFormat()
        seen["height"] = label.sizeHint().height()
        seen["lines"] = 3 * QFontMetrics(label.font()).lineSpacing()
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", record)
    confirm_save_all(None, [("<b>new</b>.png", False), ("b.png", False), ("c.png", True)])

    assert seen["text"].splitlines() == [
        "<b>new</b>.png",
        "b.png",
        "c.png (asks where to save it)",
    ]
    assert seen["format"] == Qt.PlainText
    assert seen["height"] >= seen["lines"]


def test_the_suite_wide_save_all_recorder_stands_in_for_the_real_prompt(
    save_all_prompt,
):
    assert prompts.confirm_save_all is not confirm_save_all
    assert prompts.confirm_save_all(None, [("a.png", False)]) is True
    assert save_all_prompt.calls == 1
    assert save_all_prompt.item_lists == [[("a.png", False)]]


@SHOWS_A_BOX
def test_dismissing_the_real_save_all_dialog_writes_nothing(qapp):
    """The genuine dialog, dismissed with Escape: whatever Qt hands back for
    that, it is not Save All, so the answer is no."""
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QKeyEvent

    attempts = []

    def press_escape():
        box = next(
            (w for w in qapp.topLevelWidgets() if isinstance(w, QMessageBox)), None
        )
        if box is not None:
            qapp.postEvent(
                box, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
            )
            return
        attempts.append(1)
        if len(attempts) > 50:
            qapp.exit(1)
            return
        QTimer.singleShot(10, press_escape)

    QTimer.singleShot(10, press_escape)
    assert confirm_save_all(None, [("a.png", False)]) is False
    assert len(attempts) <= 50, "never found the dialog to dismiss"


def test_the_suite_wide_zoom_level_recorder_stands_in_for_the_real_prompt(
    zoom_level_prompt,
):
    assert prompts.ask_zoom_level is not ask_zoom_level
    assert prompts.ask_zoom_level(None, ["100%", "200%"], 1) == ("", False)
    assert zoom_level_prompt.asked == [(["100%", "200%"], 1)]


@SHOWS_A_BOX
def test_dismissing_the_real_dialog_cancels(qapp):
    """The genuine `QMessageBox.question`, dismissed with Escape.

    The mapping tests above stub `question` and so cannot see what Qt really
    returns. This button set gets no explicit escape button (`escapeButton()`
    is None), so Esc comes back through the dialog's reject path rather than
    as any button the mapping names, and only the allow-list shape catches it.
    """
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QKeyEvent

    # Bounded, and it has to be: the dialog is a real modal, so a retry loop
    # that never found it would hang the run rather than fail it, and a hang
    # under the offscreen platform prints nothing to read.
    attempts = []

    def press_escape():
        box = next(
            (w for w in qapp.topLevelWidgets() if isinstance(w, QMessageBox)), None
        )
        if box is not None:
            qapp.postEvent(
                box, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
            )
            return
        attempts.append(1)
        if len(attempts) > 50:
            qapp.exit(1)
            return
        QTimer.singleShot(10, press_escape)

    QTimer.singleShot(10, press_escape)
    assert confirm_discard(None, "sprite.png") is prompts.Decision.CANCEL
    assert len(attempts) <= 50, "never found the dialog to dismiss"


# ----------------------------------------------------------------------
# The favourites' four questions
# ----------------------------------------------------------------------

confirm_replace_favourites = prompts.confirm_replace_favourites
confirm_clear_favourites = prompts.confirm_clear_favourites
confirm_favourite_save_losses = prompts.confirm_favourite_save_losses
confirm_overwrite = prompts.confirm_overwrite
confirm_discard_all = prompts.confirm_discard_all

#: Each question, its affirmative button (a custom button's text or a standard
#: button) and the safe standard button that must be the default.
FAVOURITE_PROMPTS = {
    "replace": (
        lambda: confirm_replace_favourites(None, "new.gpl", 3, 2),
        "Replace",
        QMessageBox.Cancel,
    ),
    "clear": (lambda: confirm_clear_favourites(None, 3), "Clear", QMessageBox.Cancel),
    "losses": (
        lambda: confirm_favourite_save_losses(
            None, "out.gpl", "GIMP palette", ["Alpha is not kept."]
        ),
        QMessageBox.Save,
        QMessageBox.Cancel,
    ),
    "overwrite": (
        lambda: confirm_overwrite(None, "/nowhere/out.gpl"),
        QMessageBox.Yes,
        QMessageBox.No,
    ),
    "discard_all": (
        lambda: confirm_discard_all(None, 3),
        "Discard All",
        QMessageBox.Cancel,
    ),
}


def _affirmative_button(box, affirmative):
    if isinstance(affirmative, str):
        return next(b for b in box.buttons() if b.text() == affirmative)
    return box.button(affirmative)


def _answer_favourite_prompt(monkeypatch, answer, affirmative=None) -> dict:
    """Stand in for `exec_`: show the real box, answer it `answer`, and return
    what `exec_` would, so Qt's own default and escape handling decides.

    The box is shown rather than exec'd because a real modal under the
    offscreen platform aborts the process. `unanswered` returns 0 with nothing
    clicked, which is what a box closed some other way leaves behind."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    seen = {}

    def answering(box):
        if answer == "unanswered":
            return 0
        box.show()
        seen["default"] = box.standardButton(box.defaultButton())
        if answer == "return":
            QTest.keyClick(box, Qt.Key_Return)
        elif answer == "escape":
            QTest.keyClick(box, Qt.Key_Escape)
        elif answer == "close":
            box.close()
        else:
            _affirmative_button(box, affirmative).click()
        seen["clicked"] = box.clickedButton()
        box.hide()
        return box.result()

    monkeypatch.setattr(QMessageBox, "exec_", answering)
    return seen


@pytest.mark.parametrize("which", FAVOURITE_PROMPTS)
@pytest.mark.parametrize("answer", _shown("return", "escape", "close", "unanswered"))
def test_every_favourites_question_but_its_affirmative_answers_no(
    qapp, monkeypatch, which, answer
):
    """Favourites have no undo, so Return (on the default), Escape, the close
    box and a box closed with nothing clicked all leave them alone."""
    ask, _affirmative, safe = FAVOURITE_PROMPTS[which]
    seen = _answer_favourite_prompt(monkeypatch, answer)

    assert ask() is False
    if answer != "unanswered":
        assert seen["default"] == safe
        assert seen["clicked"] is not None, "the box was dismissed without a button"


@SHOWS_A_BOX
@pytest.mark.parametrize("which", FAVOURITE_PROMPTS)
def test_every_favourites_question_answers_yes_to_its_affirmative(
    qapp, monkeypatch, which
):
    ask, affirmative, _safe = FAVOURITE_PROMPTS[which]
    _answer_favourite_prompt(monkeypatch, "affirmative", affirmative)

    assert ask() is True


def test_the_replace_question_offers_import_only_when_asked_to(qapp, monkeypatch):
    """A stock set has no import path, so its question drops the hint."""
    said = []
    monkeypatch.setattr(
        QMessageBox, "exec_", lambda self: said.append(self.informativeText()) or 0
    )

    confirm_replace_favourites(None, "new.gpl", 3, 2)
    confirm_replace_favourites(None, "Classic 32", 3, 32, import_hint=False)

    assert said == [
        "Favourites have no undo. Import Colours adds to them instead.",
        "Favourites have no undo.",
    ]


def test_the_clear_question_counts_the_favourites_it_would_remove(qapp, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "exec_", lambda self: said.append(self.text()) or 0)

    confirm_clear_favourites(None, 1)
    confirm_clear_favourites(None, 24)

    assert said == ["Clear your 1 favourite?", "Clear your 24 favourites?"]


def test_the_suite_wide_favourite_recorders_stand_in_for_the_real_prompts(
    favourite_prompts,
):
    """The autouse fixture is what stops these four modals aborting pytest,
    and each answers no until a test says otherwise."""
    for name, recorder in (
        ("confirm_replace_favourites", favourite_prompts.replace),
        ("confirm_clear_favourites", favourite_prompts.clear),
        ("confirm_favourite_save_losses", favourite_prompts.losses),
        ("confirm_overwrite", favourite_prompts.overwrite),
    ):
        assert getattr(prompts, name) is recorder is not globals()[name]
        assert recorder.answer is False


# ----------------------------------------------------------------------
# The batch prompts' plural wording
# ----------------------------------------------------------------------

choose_drop_destination = prompts.choose_drop_destination
choose_canvas_fit = prompts.choose_canvas_fit


def _captured_wording(monkeypatch, call):
    """Run `call` against a `QMessageBox` that never shows, returning the two
    strings it was given.

    `exec_` is stubbed rather than driven: the wording is what is under test,
    and a real modal under the offscreen platform aborts the process rather
    than failing a test. Returning 0 leaves `clickedButton()` empty, so every
    caller here comes back as its own Cancel, which these tests ignore.

    Every caller requests `qapp`: the prompt builds a real `QMessageBox`, and
    constructing one before any `QApplication` exists aborts the process.
    """
    said = {}
    monkeypatch.setattr(
        QMessageBox, "setText", lambda self, text: said.__setitem__("text", text)
    )
    monkeypatch.setattr(
        QMessageBox,
        "setInformativeText",
        lambda self, text: said.__setitem__("informative", text),
    )
    monkeypatch.setattr(QMessageBox, "exec_", lambda self: 0)
    call()
    return said


def test_the_drop_destination_prompt_names_one_file_by_name(qapp, monkeypatch):
    said = _captured_wording(
        monkeypatch, lambda: choose_drop_destination(None, ["sprite.png"])
    )
    assert said["text"] == "sprite.png was dropped."


def test_the_drop_destination_prompt_counts_a_batch_and_names_the_first_few(
    qapp, monkeypatch
):
    """Four files, three named and the tail counted: a dialog listing forty
    filenames is a dialog nobody reads."""
    names = ["a.png", "b.png", "c.png", "d.png"]
    said = _captured_wording(
        monkeypatch, lambda: choose_drop_destination(None, names)
    )
    assert said["text"] == "4 files were dropped."
    assert "a.png, b.png, c.png" in said["informative"]
    assert "and 1 more" in said["informative"]


def test_the_canvas_fit_prompt_speaks_of_one_image_by_default(qapp, monkeypatch):
    doc_size, image_size = Size(8, 8), Size(16, 16)
    said = _captured_wording(
        monkeypatch, lambda: choose_canvas_fit(None, doc_size, image_size)
    )
    assert "The image being imported is 16x16" in said["text"]
    assert "the whole image?" in said["informative"]


def test_the_canvas_fit_prompt_speaks_of_a_batch_when_told_it_is_one(
    qapp, monkeypatch
):
    """A sentence phrased about "the dropped image" would be naming one file
    while deciding for three."""
    doc_size, image_size = Size(8, 8), Size(16, 16)
    said = _captured_wording(
        monkeypatch, lambda: choose_canvas_fit(None, doc_size, image_size, count=3)
    )
    assert "The 3 images being imported need 16x16" in said["text"]
    assert "all of them?" in said["informative"]


def test_the_delete_macro_prompt_shows_a_markup_title_as_typed(qapp, monkeypatch):
    """A render fact: `<b>x</b>` taken as markup lays out as one bold "x",
    far narrower than the literal sentence."""
    seen = {}

    def record(self):
        label = self.findChild(QLabel, "qt_msgbox_label")
        seen["text"] = label.text()
        seen["width"] = label.sizeHint().width()
        seen["literal"] = QFontMetrics(label.font()).horizontalAdvance(label.text())
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "exec_", record)
    assert confirm_delete_macro(None, "<b>x</b>") is False

    assert seen["text"] == 'Delete the macro "<b>x</b>"?'
    assert seen["width"] >= seen["literal"]


@pytest.mark.parametrize(
    "typed, accepted, expected",
    [("  Outline ", True, "Outline"), ("", True, "Macro 3"), ("   ", True, "Macro 3"),
     ("Outline", False, None)],
)
def test_the_macro_title_prompt_prefills_and_takes_the_default_for_a_blank_ok(
    qapp, monkeypatch, typed, accepted, expected
):
    from PyQt5.QtWidgets import QInputDialog

    seen = []

    def get_text(*args, **kwargs):
        seen.append(kwargs)
        return typed, accepted

    monkeypatch.setattr(QInputDialog, "getText", get_text)
    assert ask_macro_title(None, 2, default="Macro 3") == expected
    assert ask_macro_title(None, 2, default="Macro 3", text="Mine") == expected
    assert [kwargs["text"] for kwargs in seen] == ["Macro 3", "Mine"]


@pytest.mark.parametrize(
    "answer, expected",
    _shown(("Replace", "replace"), ("Choose Another Name", "rename"), ("Cancel", None),
           ("return", "rename"), ("escape", None), ("unanswered", None)),
)
def test_the_macro_replace_prompt_buttons_default_and_dismissal(
    qapp, monkeypatch, answer, expected
):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    seen = {}

    def respond(box):
        buttons = {button.text(): button for button in box.buttons()}
        seen["text"] = box.text()
        seen["format"] = box.textFormat()
        seen["buttons"] = set(buttons)
        seen["default"] = box.defaultButton().text()
        if answer == "unanswered":
            return 0
        box.show()
        try:
            if answer == "return":
                QTest.keyClick(box, Qt.Key_Return)
            elif answer == "escape":
                QTest.keyClick(box, Qt.Key_Escape)
            else:
                buttons[answer].click()
            return box.result()
        finally:
            box.hide()

    monkeypatch.setattr(QMessageBox, "exec_", respond)
    assert ask_macro_replace(None, "<b>x</b>") == expected
    assert seen == {
        "text": 'A macro called "<b>x</b>" already exists.',
        "format": Qt.PlainText,
        "buttons": {"Replace", "Choose Another Name", "Cancel"},
        "default": "Choose Another Name",
    }


def test_the_macro_title_taken_box_is_ok_only(qapp, monkeypatch):
    seen = {}

    def record(box):
        seen["text"] = box.text()
        seen["buttons"] = [button.text() for button in box.buttons()]
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec_", record)
    assert show_macro_title_taken(None, "Outline") is None
    assert seen == {"text": 'Another macro is already called "Outline".', "buttons": ["OK"]}


@pytest.mark.parametrize(
    "answer, expected",
    _shown(
        ("all", "all"),
        ("one", "one"),
        ("cancel", None),
        ("return", "all"),
        ("escape", None),
        ("close", None),
        ("unanswered", None),
    ),
)
def test_selection_run_prompt_buttons_default_and_dismissal(qapp, monkeypatch, answer, expected):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    seen = {}

    def respond(box):
        buttons = {button.text(): button for button in box.buttons()}
        seen["title"] = box.windowTitle()
        seen["text"] = box.text()
        seen["format"] = box.textFormat()
        seen["buttons"] = set(buttons)
        seen["default"] = box.defaultButton().text()
        seen["escape"] = box.standardButton(box.escapeButton())
        if answer == "unanswered":
            return 0
        box.show()
        try:
            if answer == "return":
                QTest.keyClick(box, Qt.Key_Return)
            elif answer == "escape":
                QTest.keyClick(box, Qt.Key_Escape)
            elif answer == "close":
                box.close()
            else:
                label = {
                    "all": "Apply to 4 Images", "one": "This Image Only", "cancel": "Cancel",
                }[answer]
                buttons[label].click()
            return box.result()
        finally:
            box.hide()

    monkeypatch.setattr(QMessageBox, "exec_", respond)
    assert ask_selection_run(None, "Blur", 4) == expected
    assert seen == {
        "title": "Blur",
        "text": "Apply Blur to 4 selected images?",
        "format": Qt.PlainText,
        "buttons": {"Apply to 4 Images", "This Image Only", "Cancel"},
        "default": "Apply to 4 Images",
        "escape": QMessageBox.Cancel,
    }


@pytest.mark.parametrize("count", [2, 17])
def test_selection_run_prompt_counts_images_and_keeps_a_macro_title_literal(
    qapp, monkeypatch, count,
):
    from PyQt5.QtCore import Qt

    seen = {}

    def record(box):
        label = box.findChild(QLabel, "qt_msgbox_label")
        seen["text"] = label.text()
        seen["format"] = label.textFormat()
        seen["default"] = box.defaultButton().text()
        seen["parent"] = box.parentWidget()
        return 0

    monkeypatch.setattr(QMessageBox, "exec_", record)
    parent = QLabel()
    try:
        assert ask_selection_run(parent, "<b>Macro</b>", count) is None
        assert seen == {
            "text": f"Apply <b>Macro</b> to {count} selected images?",
            "format": Qt.PlainText,
            "default": f"Apply to {count} Images",
            "parent": parent,
        }
    finally:
        parent.close()


WAY_OUT = "A plain click on a thumbnail, or Escape, selects just one image."


@pytest.mark.parametrize(
    "keywords, expected",
    [
        ({}, WAY_OUT),
        ({"layers": 0}, WAY_OUT),
        ({"layers": 1}, WAY_OUT),
        (
            {"layers": 3},
            "Each image's active layer is used. This Image Only uses the 3 selected layers."
            f"\n{WAY_OUT}",
        ),
    ],
)
def test_selection_run_prompt_names_the_way_out_and_the_layers_only_when_several(
    qapp, monkeypatch, keywords, expected,
):
    seen = {}

    def record(box):
        seen["informative"] = box.informativeText()
        seen["text"] = box.text()
        return 0

    monkeypatch.setattr(QMessageBox, "exec_", record)
    assert ask_selection_run(None, "Blur", 2, **keywords) is None
    assert seen == {"informative": expected, "text": "Apply Blur to 2 selected images?"}


# ----------------------------------------------------------------------
# Quitting with several unsaved images
# ----------------------------------------------------------------------

confirm_quit_many = prompts.confirm_quit_many


@pytest.mark.parametrize(
    "answer, expected",
    _shown(
        ("Save All", prompts.QuitChoice.SAVE_ALL),
        ("Discard All", prompts.QuitChoice.DISCARD_ALL),
        ("Review Each...", prompts.QuitChoice.REVIEW),
        ("return", prompts.QuitChoice.SAVE_ALL),
        ("escape", prompts.QuitChoice.CANCEL),
        ("close", prompts.QuitChoice.CANCEL),
        ("unanswered", prompts.QuitChoice.CANCEL),
    ),
)
def test_the_quit_question_maps_only_its_named_buttons(qapp, monkeypatch, answer, expected):
    """Return lands on Save All; every way out that is not a named button
    is Cancel, so walking away from the question loses nothing."""
    named = answer not in ("return", "escape", "close", "unanswered")
    _answer_favourite_prompt(monkeypatch, "affirmative" if named else answer, answer)

    assert confirm_quit_many(None, ["a.png", "b.png"]) is expected


def test_the_quit_question_counts_and_lists_the_images_as_typed(qapp, monkeypatch):
    seen = {}

    def record(box):
        seen["text"] = box.text()
        seen["informative"] = box.informativeText()
        label = box.findChild(QLabel, "qt_msgbox_informativelabel")
        seen["plain"] = label.textFormat()
        return 0

    monkeypatch.setattr(QMessageBox, "exec_", record)
    names = [f"<b>{i}</b>.png" for i in range(12)]
    confirm_quit_many(None, names)

    from PyQt5.QtCore import Qt

    assert seen["text"] == "12 images have unsaved changes."
    assert seen["informative"].splitlines() == names[:10] + ["...and 2 more"]
    assert seen["plain"] == Qt.PlainText


def test_the_suite_wide_quit_recorder_stands_in_for_both_real_prompts(quit_many_prompt):
    assert prompts.confirm_quit_many is not confirm_quit_many
    assert prompts.confirm_discard_all is not confirm_discard_all
    assert prompts.confirm_quit_many(None, ["a", "b"]) is prompts.QuitChoice.REVIEW
    assert prompts.confirm_discard_all(None, 2) is True
    assert quit_many_prompt.name_lists == [["a", "b"]]
    assert quit_many_prompt.confirm_counts == [2]


@SHOWS_A_BOX
def test_enter_on_the_run_addon_question_answers_no(qapp):
    """Regression: the stay-on-top flags once cleared No's default, so Enter ran the code."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    box = prompts.addon_consent_box(None, "/addons/example.py")
    box.show()
    qapp.processEvents()
    try:
        QTest.keyClick(box, Qt.Key_Return)
        assert box.clickedButton() is box.button(QMessageBox.No)
    finally:
        box.close()
        box.deleteLater()
        qapp.processEvents()


# ----------------------------------------------------------------------
# Pixel Aspect's Custom... dialog
# ----------------------------------------------------------------------


def _aspect_dialog(qapp, current, width=None, height=None):
    from fractions import Fraction

    dialog = prompts.pixel_aspect_dialog(None, Fraction(current))
    if width is not None:
        dialog.width_spin.setValue(width)
    if height is not None:
        dialog.height_spin.setValue(height)
    qapp.processEvents()
    return dialog


def test_the_custom_aspect_dialog_says_what_a_usable_shape_is(qapp):
    dialog = _aspect_dialog(qapp, "6/5")
    try:
        assert (dialog.width_spin.value(), dialog.height_spin.value()) == (5, 6)
        assert dialog.ok_button.isEnabled()
        assert dialog.sentence.text() == "Pixels show 1.2 times taller than wide."
        dialog.width_spin.setValue(5)
        dialog.height_spin.setValue(3)
        assert dialog.sentence.text() == "Pixels show 1.67 times wider than tall."
        assert dialog.ok_button.isEnabled()
        assert str(dialog.aspect()) == "3/5"
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize(
    "width, height, sentence",
    [
        (4, 4, "Square: turn Aspect-Corrected View off instead."),
        (1, 5, "Too far from square: 1:4 to 4:1."),
        (16, 3, "Too far from square: 1:4 to 4:1."),
    ],
)
def test_the_custom_aspect_dialog_refuses_square_and_past_four(qapp, width, height, sentence):
    dialog = _aspect_dialog(qapp, "6/5", width, height)
    try:
        assert not dialog.ok_button.isEnabled()
        assert dialog.sentence.text() == sentence
        # Back to a usable shape, OK comes back.
        dialog.width_spin.setValue(5)
        dialog.height_spin.setValue(6)
        assert dialog.ok_button.isEnabled()
    finally:
        dialog.deleteLater()


def test_the_custom_aspect_dialog_prefills_from_the_shape_or_from_5_by_6(qapp):
    """Width is the denominator; terms past the spin boxes start at 5 by 6."""
    for current, expected in (("3/5", (5, 3)), ("4/15", (15, 4)), ("17/16", (5, 6))):
        dialog = _aspect_dialog(qapp, current)
        try:
            assert (dialog.width_spin.value(), dialog.height_spin.value()) == expected
        finally:
            dialog.deleteLater()


def test_the_suite_wide_pixel_aspect_recorder_stands_in_for_the_real_prompt(
    pixel_aspect_prompt,
):
    from fractions import Fraction

    assert prompts.ask_pixel_aspect(None, Fraction(6, 5)) is None
    assert pixel_aspect_prompt.asked == [(Fraction(6, 5),)]
