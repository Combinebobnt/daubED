"""The prompts that stand between the user and something irreversible:
throwing unsaved work away, writing over several files at once, and running
code the program did not ship.

Module-level functions rather than `MainWindow` methods so the test suite has
a single patch target per prompt that is **not** `QMessageBox.question`
itself. That class method is also how the truecolour-paste offer is raised,
and patching it wholesale would take that dialog's own tests down with it.

Qt-dependent, so `ui/` is its home; `core/` and `io/` stay Qt-free by hard
rule, and so does the addon loader that `confirm_addon` answers for.
"""

from enum import Enum, auto
from fractions import Fraction
from pathlib import Path
from typing import Literal

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QSpinBox,
    QVBoxLayout,
)

from daubed.render.viewport import (
    MAX_PIXEL_ASPECT,
    MIN_PIXEL_ASPECT,
    PIXEL_ASPECT_SQUARE,
    PIXEL_ASPECT_TALL,
    pixel_aspect_terms,
)


class Decision(Enum):
    """What the user chose when asked to discard unsaved work."""

    SAVE = auto()
    DISCARD = auto()
    CANCEL = auto()


def confirm_discard(parent, name: str) -> Decision:
    """Ask whether to save `name` before an action that would discard it.

    Save is both the default button and the safe answer to a stray Return.

    **The mapping is an allow-list: only Save and Discard proceed, and
    everything else is Cancel.** That is load-bearing rather than tidy. Qt
    assigns this button set no explicit escape button (measured, its
    `escapeButton()` is None), so dismissing the prompt with Esc or the
    window manager's close box comes back through the dialog's reject path
    rather than as a button anything here named. Enumerating the discarding
    answers instead would make walking away from the prompt destroy the
    document.
    """
    answer = QMessageBox.question(
        parent,
        "Save changes?",
        f"{name} has unsaved changes.\n\nSave them before continuing?",
        QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        QMessageBox.Save,
    )
    if answer == QMessageBox.Save:
        return Decision.SAVE
    if answer == QMessageBox.Discard:
        return Decision.DISCARD
    return Decision.CANCEL


def show_save_refusal(parent, title: str, text: str) -> None:
    """Say that a save was refused, with OK as the only answer.

    No Save button on purpose: the codec has already said it cannot write
    this document, so offering one could only lead to a failed write.
    """
    QMessageBox.warning(parent, title, text, QMessageBox.Ok, QMessageBox.Ok)


def confirm_discard_many(parent, names: list[str], *, subject: str = "group") -> Decision:
    """Ask once whether to save every dirty file in `names` before closing a
    named group or the strip selection, rather than asking once per file.

    Built as a `QMessageBox` instance, not through the `.question()`
    convenience `confirm_discard` uses: that convenience takes no
    `informativeText`, and the file list belongs there rather than folded
    into the main text, the same split `choose_canvas_fit` and
    `choose_drop_destination` already use for their own second line. Save
    All is both the default button and the safe answer to a stray Return,
    matching `confirm_discard`'s own Save default.

    **The allow-list mapping is copied from `confirm_discard`, not the
    measurement behind it.** That docstring records Qt assigning *its*
    button set (`Save | Discard | Cancel`) no explicit escape button; this
    dialog uses a different set (`SaveAll | Discard | Cancel`), and nothing
    here assumes the two behave identically. The allow-list is what makes
    either case safe regardless: only SaveAll and Discard proceed, and
    everything else, escape button or not, comes back CANCEL.

    The file list is capped at ten, with "...and N more" past that, so a
    group of forty dirty files cannot grow the dialog past the screen.
    """
    shown = names[:10]
    lines = "\n".join(shown)
    if len(names) > 10:
        lines += f"\n...and {len(names) - 10} more"
    count = len(names)
    noun = "file" if count == 1 else "files"

    box = QMessageBox(parent)
    box.setWindowTitle("Save changes?")
    if subject == "selected":
        verb = "has" if count == 1 else "have"
        box.setText(f"{count} of the selected images {verb} unsaved changes.")
    else:
        box.setText(f"{count} {noun} in this group have unsaved changes.")
    box.setInformativeText(f"Save them before continuing?\n\n{lines}")
    box.setStandardButtons(
        QMessageBox.SaveAll | QMessageBox.Discard | QMessageBox.Cancel
    )
    box.setDefaultButton(QMessageBox.SaveAll)
    answer = box.exec_()

    if answer == QMessageBox.SaveAll:
        return Decision.SAVE
    if answer == QMessageBox.Discard:
        return Decision.DISCARD
    return Decision.CANCEL


class QuitChoice(Enum):
    """What the user chose when quitting with several unsaved images."""

    SAVE_ALL = auto()
    DISCARD_ALL = auto()
    REVIEW = auto()
    CANCEL = auto()


def confirm_quit_many(parent, names: list[str]) -> QuitChoice:
    """Ask once, at quit, what to do with every image in `names` (two or
    more, each with unsaved changes), rather than one prompt per image.

    Save All is the default, so a stray Return keeps work. Review Each asks
    about the images one at a time, as a quit with one unsaved image does.
    An allow-list like `confirm_discard`: only the three named answers
    proceed, and Escape or the close box comes back CANCEL.
    """
    count = len(names)
    shown = "\n".join(names[:SAVE_ALL_SHOWN])
    if count > SAVE_ALL_SHOWN:
        shown += f"\n...and {count - SAVE_ALL_SHOWN} more"
    box = QMessageBox(parent)
    box.setWindowTitle("Save changes?")
    box.setIcon(QMessageBox.Question)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"{count} images have unsaved changes.")
    box.setInformativeText(shown)
    # A document name is the user's own text, so it must not render as markup.
    informative = box.findChild(QLabel, "qt_msgbox_informativelabel")
    if informative is not None:
        informative.setTextFormat(Qt.PlainText)
    save_all = box.addButton("Save All", QMessageBox.AcceptRole)
    discard_all = box.addButton("Discard All", QMessageBox.DestructiveRole)
    review = box.addButton("Review Each...", QMessageBox.ActionRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(save_all)
    box.setEscapeButton(cancel)
    box.exec_()
    clicked = box.clickedButton()
    if clicked is save_all:
        return QuitChoice.SAVE_ALL
    if clicked is discard_all:
        return QuitChoice.DISCARD_ALL
    if clicked is review:
        return QuitChoice.REVIEW
    return QuitChoice.CANCEL


def confirm_discard_all(parent, count: int) -> bool:
    """The second question Discard All asks: whether to really throw away
    the unsaved changes in `count` images. Only Discard All answers yes, and
    Cancel is the default, so a double-tapped Return discards nothing."""
    box = QMessageBox(parent)
    box.setWindowTitle("Discard all changes?")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"Discard the unsaved changes in {count} images?")
    box.setInformativeText("This cannot be undone.")
    discard = box.addButton("Discard All", QMessageBox.DestructiveRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec_()
    return box.clickedButton() is discard


def confirm_undo_over_edits(parent, action: str) -> bool:
    """Whether to undo `action` ("Add 3 Regions") in the Recolour Wizard
    when the user has edited by hand since, which the undo throws away.
    Cancel is the default."""
    box = QMessageBox(parent)
    box.setWindowTitle(f"Undo {action}?")
    box.setIcon(QMessageBox.Question)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"Undo {action}?")
    box.setInformativeText("The changes made since then are undone as well.")
    undo = box.addButton("Undo", QMessageBox.DestructiveRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec_()
    return box.clickedButton() is undo


#: How many documents `confirm_save_all` names in the dialog itself.
SAVE_ALL_SHOWN = 10


def confirm_save_all(parent, items: list[tuple[str, bool]]) -> bool:
    """Ask before Save All writes anything, listing what it would write.

    `items` is one `(name, asks_where)` pair per document, in strip order;
    `asks_where` marks one that has no file it can be written back to (an
    untitled image, or one opened from a format that cannot be written), so
    Save All will ask for a location for it rather than write it in place.

    Save All is the default button. The mapping is an allow-list, as in
    `confirm_discard`: only Save All proceeds, and Cancel, Escape, the close
    box or anything else writes nothing.

    The list in the dialog is capped at `SAVE_ALL_SHOWN` names with "...and N
    more" past that, the same cap `confirm_discard_many` uses, so a long list
    cannot grow the dialog past the screen; the full list goes in the
    details pane only then, so nothing is hidden from the user.
    """

    def line(name: str, asks_where: bool) -> str:
        return f"{name} (asks where to save it)" if asks_where else name

    lines = [line(name, asks_where) for name, asks_where in items]
    shown = "\n".join(lines[:SAVE_ALL_SHOWN])
    if len(lines) > SAVE_ALL_SHOWN:
        shown += f"\n...and {len(lines) - SAVE_ALL_SHOWN} more"
    count = len(items)
    noun = "image" if count == 1 else "images"

    box = QMessageBox(parent)
    box.setWindowTitle("Save All")
    box.setText(f"Save {count} changed {noun}?")
    box.setInformativeText(shown)
    # A document name is the user's own text, so `<b>x</b>.png` must not render
    # as markup. `setTextFormat` reaches only the main label, not this one.
    informative = box.findChild(QLabel, "qt_msgbox_informativelabel")
    if informative is not None:
        informative.setTextFormat(Qt.PlainText)
    if len(lines) > SAVE_ALL_SHOWN:
        box.setDetailedText("\n".join(lines))
    box.setStandardButtons(QMessageBox.SaveAll | QMessageBox.Cancel)
    box.setDefaultButton(QMessageBox.SaveAll)
    return box.exec_() == QMessageBox.SaveAll


class CanvasFit(Enum):
    """What to do when an import is bigger than the document it lands in."""

    KEEP = auto()
    EXPAND = auto()
    CANCEL = auto()


def choose_canvas_fit(parent, doc_size, image_size, count: int = 1) -> CanvasFit:
    """Ask whether an over-size import should clip or grow the canvas.

    **`count` and `image_size` describe a batch, not one file.** A multi-file
    import asks this once, against the combined size every source needs, so a
    sentence phrased about "the image being imported" would be naming one
    file while deciding for three.

    **An allow-list, the same shape as `confirm_discard`:** only Keep and
    Expand proceed, and Esc or the window manager's close box comes back as
    Cancel rather than as a silent pick between the two real answers.

    Defaults to Keep, matching `_offer_truecolour_paste`'s own precedent of
    defaulting to whichever answer changes the document least: expanding a
    canvas is not undone by walking away from this dialog the way a
    not-yet-applied paste is, so the safer default is the one that leaves the
    document's own size alone.
    """
    box = QMessageBox(parent)
    box.setWindowTitle("Import is larger than the canvas")
    if count == 1:
        box.setText(
            f"The image being imported is {image_size.w}x{image_size.h}, "
            f"larger than this document's {doc_size.w}x{doc_size.h} canvas."
        )
        box.setInformativeText(
            "Keep the canvas size and clip what does not fit, or expand the "
            "canvas to hold the whole image?"
        )
    else:
        box.setText(
            f"The {count} images being imported need "
            f"{image_size.w}x{image_size.h} between them, larger than this "
            f"document's {doc_size.w}x{doc_size.h} canvas."
        )
        box.setInformativeText(
            "Keep the canvas size and clip what does not fit, or expand the "
            "canvas to hold all of them?"
        )
    keep = box.addButton("Keep Canvas", QMessageBox.AcceptRole)
    expand = box.addButton("Expand Canvas", QMessageBox.AcceptRole)
    box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(keep)
    box.exec_()
    clicked = box.clickedButton()
    if clicked is keep:
        return CanvasFit.KEEP
    if clicked is expand:
        return CanvasFit.EXPAND
    return CanvasFit.CANCEL


class Destination(Enum):
    """What a dropped file, or a dropped image payload, should become."""

    OPEN = auto()
    IMPORT = auto()
    CANCEL = auto()


def choose_drop_destination(parent, names: list[str]) -> Destination:
    """Ask whether the dropped files should open as their own documents or
    land as layers in the one already open.

    **Asked once for the whole batch, so it takes the whole list.** A drag
    carries however many files the user selected, and asking per file would
    put N identical dialogs in front of one gesture.

    **An allow-list, the same shape as `confirm_discard` and
    `choose_canvas_fit`:** only Open and Import proceed, and Esc or the window
    manager's close box comes back as Cancel. Only raised with a document open
    that can hold an import (`_handle_dropped_files`'s own gate); with nothing
    open, or nothing it could import into, Open is the only sensible answer
    and asking would be friction with one possible reply.

    Defaults to Open, matching today's drop behaviour: a user who drops a file
    without reading the dialog gets what a drop has always done.
    """
    box = QMessageBox(parent)
    box.setWindowTitle("Open or import?")
    if len(names) == 1:
        box.setText(f"{names[0]} was dropped.")
        box.setInformativeText(
            "Open it as its own document, or import its layers into the one "
            "already open?"
        )
    else:
        shown = ", ".join(names[:3])
        if len(names) > 3:
            shown += f", and {len(names) - 3} more"
        box.setText(f"{len(names)} files were dropped.")
        box.setInformativeText(
            f"{shown}\n\nOpen them as their own documents, or import their "
            "layers into the one already open?"
        )
    open_button = box.addButton("Open", QMessageBox.AcceptRole)
    import_button = box.addButton("Import as Layers", QMessageBox.AcceptRole)
    box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(open_button)
    box.exec_()
    clicked = box.clickedButton()
    if clicked is open_button:
        return Destination.OPEN
    if clicked is import_button:
        return Destination.IMPORT
    return Destination.CANCEL


def zoom_level_dialog(parent, items: list[str], current: int) -> QInputDialog:
    """Zoom To's dialog, built but not run: an editable list of `items` with
    `current` preselected, and **no completer**.

    Built by hand rather than through `QInputDialog.getItem` for that last
    part. An editable combo completes inline against its items, so typing
    `80` and pressing Return returned `800%`, and a level between two steps
    became a different step without a word.
    """
    dialog = QInputDialog(parent)
    dialog.setWindowTitle("Zoom To")
    dialog.setLabelText("Zoom level:")
    dialog.setComboBoxItems(items)
    dialog.setComboBoxEditable(True)
    dialog.setTextValue(items[current])
    combo = dialog.findChild(QComboBox)
    combo.setCompleter(None)
    return dialog


def ask_zoom_level(parent, items: list[str], current: int) -> tuple[str, bool]:
    """Run Zoom To's dialog: the text as typed or picked, and whether it was
    accepted. The window's one patch target for this prompt."""
    dialog = zoom_level_dialog(parent, items, current)
    accepted = dialog.exec_() == QInputDialog.Accepted
    return dialog.textValue(), accepted


#: The largest width or height the Custom pixel aspect dialog takes.
PIXEL_ASPECT_MAX_TERM = 16


class PixelAspectDialog(QDialog):
    """Pixel Aspect's Custom...: "Draw each pixel [W] wide by [H] tall", with a
    sentence saying what that shape is, or why OK is off.

    Asks for the pixel's own shape rather than a game resolution and a screen
    ratio: the presets already name the modes that matter, and a second way
    to say the same number is one more thing to get wrong.
    """

    def __init__(self, parent, current: Fraction) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pixel Aspect")
        current = Fraction(current)
        height, width = current.numerator, current.denominator
        if max(height, width) > PIXEL_ASPECT_MAX_TERM:
            height, width = PIXEL_ASPECT_TALL.numerator, PIXEL_ASPECT_TALL.denominator

        self.width_spin = QSpinBox(self)
        self.height_spin = QSpinBox(self)
        for spin, value, name in (
            (self.width_spin, width, "Pixel width"),
            (self.height_spin, height, "Pixel height"),
        ):
            spin.setRange(1, PIXEL_ASPECT_MAX_TERM)
            spin.setValue(value)
            spin.setAccessibleName(name)
            spin.valueChanged.connect(self._refresh)

        row = QHBoxLayout()
        lead = QLabel("Draw each pixel", self)
        lead.setBuddy(self.width_spin)
        row.addWidget(lead)
        row.addWidget(self.width_spin)
        row.addWidget(QLabel("wide by", self))
        row.addWidget(self.height_spin)
        row.addWidget(QLabel("tall", self))
        row.addStretch(1)

        self.sentence = QLabel(self)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.ok_button = self.buttons.button(QDialogButtonBox.Ok)

        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.sentence)
        layout.addWidget(self.buttons)
        self._refresh()

    def aspect(self) -> Fraction:
        """The shape the spin boxes hold, height over width."""
        return Fraction(self.height_spin.value(), self.width_spin.value())

    def _refresh(self) -> None:
        aspect = self.aspect()
        if aspect == PIXEL_ASPECT_SQUARE:
            text, usable = "Square: turn Aspect-Corrected View off instead.", False
        elif not MIN_PIXEL_ASPECT <= aspect <= MAX_PIXEL_ASPECT:
            text, usable = "Too far from square: 1:4 to 4:1.", False
        else:
            number, word = pixel_aspect_terms(aspect)
            way = "taller than wide" if word == "tall" else "wider than tall"
            text, usable = f"Pixels show {number} times {way}.", True
        self.sentence.setText(text)
        self.ok_button.setEnabled(usable)


def pixel_aspect_dialog(parent, current: Fraction) -> PixelAspectDialog:
    """Pixel Aspect's Custom... dialog, built but not run, prefilled from
    `current` (from 5 by 6 when its terms are past the spin boxes' range)."""
    return PixelAspectDialog(parent, current)


def ask_pixel_aspect(parent, current: Fraction) -> Fraction | None:
    """Run the Custom pixel aspect dialog: the shape on OK, `None` on Cancel.
    The window's one patch target for this prompt."""
    dialog = pixel_aspect_dialog(parent, current)
    if dialog.exec_() != QDialog.Accepted:
        return None
    return dialog.aspect()


def confirm_addon(parent, path) -> bool:
    """Ask whether to run an addon whose exact contents have not been agreed
    to before, and say plainly what running one means.

    **Every answer that is not Yes is No**, including Esc and the window
    manager's close box, which is the safe direction here: walking away from
    the question leaves the file unrun and the question asked again next
    time, where the mirror-image mapping would run it.

    Kept on top of other windows deliberately. The launcher's progress window
    is always-on-top and cannot be closed while it waits for the editor to
    signal that it started, so a prompt without this hint can open behind it
    and read as a hang.

    Not an enable/disable UI, and not to be grown into one: there is no list
    to manage and no per-addon state beyond "this exact content was agreed to
    once".
    """
    return addon_consent_box(parent, path).exec_() == QMessageBox.Yes


def addon_consent_box(parent, path) -> QMessageBox:
    """`confirm_addon`'s box, built but not shown, so the help can picture it."""
    name = Path(path).name
    box = QMessageBox(parent)
    box.setWindowTitle("Run addon?")
    box.setIcon(QMessageBox.Warning)
    box.setText(f"{name} is new or has changed since you last ran it.")
    box.setInformativeText(
        "An addon is ordinary Python code, and it runs with your full "
        "account privileges: it can read, change and delete anything you "
        f"can.\n\nOnly run it if you put it there on purpose.\n\n{path}"
    )
    box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    # Flags first: setting them afterwards drops No's default, and Enter then runs the addon.
    box.setWindowFlags(box.windowFlags() | Qt.WindowStaysOnTopHint)
    box.setDefaultButton(QMessageBox.No)
    return box


def confirm_script(parent, path) -> bool:
    """Ask whether to run a script whose exact contents have not been agreed
    to before. `confirm_addon`'s question, for the Scripts menu: the same
    privileges, and every answer that is not Yes is No."""
    name = Path(path).name
    box = QMessageBox(parent)
    box.setWindowTitle("Run script?")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"{name} is new or has changed since you last ran it.")
    box.setInformativeText(
        "A script is ordinary Python code, and it runs with your full "
        "account privileges: it can read, change and delete anything you "
        f"can.\n\nOnly run it if you put it there on purpose.\n\n{path}"
    )
    box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    box.setDefaultButton(QMessageBox.No)
    return box.exec_() == QMessageBox.Yes


def show_script_failure(parent, title: str, text: str, detail: str = "") -> None:
    """Say a script failed, or could not be fully rolled back. OK only: by
    the time this shows, the run is over and there is nothing to decide.
    `detail` (the traceback and the script's output) goes behind Show Details."""
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Critical)
    box.setTextFormat(Qt.PlainText)
    box.setText(text)
    if detail:
        box.setDetailedText(detail)
    box.setStandardButtons(QMessageBox.Ok)
    box.exec_()


#: `ask_selection_run`'s last informative line. Escape counts from the canvas
#: and from the strip, the two places it drops a multi-selection.
SELECTION_RUN_WAY_OUT = "A plain click on a thumbnail, or Escape, selects just one image."


def ask_selection_run(
    parent, title: str, count: int, *, layers: int = 0
) -> Literal["all", "one"] | None:
    """Choose all selected images, the active one only, or cancel the run.

    Called before an operation's dialog so its scope is clear while setting
    values. Only the two named apply buttons proceed; dismissing cancels.
    `layers`, when more than one, is how many layers are selected in the
    active image: a run over every image uses each one's active layer, and
    the answer "This Image Only" runs over those layers, so the box says so.

    The box also names the way back to one image, since a multi-selection
    otherwise asks this on every later operation.
    """
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Question)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"Apply {title} to {count} selected images?")
    lines = []
    if layers > 1:
        lines.append(
            f"Each image's active layer is used. This Image Only uses the {layers} "
            "selected layers."
        )
    lines.append(SELECTION_RUN_WAY_OUT)
    box.setInformativeText("\n".join(lines))
    apply_all = box.addButton(f"Apply to {count} Images", QMessageBox.AcceptRole)
    apply_one = box.addButton("This Image Only", QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(apply_all)
    box.setEscapeButton(cancel)
    box.exec_()
    clicked = box.clickedButton()
    if clicked is apply_all:
        return "all"
    if clicked is apply_one:
        return "one"
    return None


def ask_macro_title(
    parent, step_count: int, *, default: str, text: str | None = None
) -> str | None:
    """Ask what to call a new macro, the field starting as `text` (or
    `default` when that is None). The trimmed title, `default` for a blank
    OK, or None on Cancel, which means "do not save it".

    Here rather than inline for the module's reason: a patch target that is
    not `QInputDialog.getText` itself, which the group commands also use.
    """
    steps = "1 step" if step_count == 1 else f"{step_count} steps"
    title, accepted = QInputDialog.getText(
        parent,
        "Save macro",
        f"Recorded {steps}. Name this macro:",
        text=default if text is None else text,
    )
    if not accepted:
        return None
    return title.strip() or default


def ask_macro_replace(parent, title: str) -> Literal["replace", "rename"] | None:
    """A new macro's title is one another macro already has: "replace" to
    overwrite that macro, "rename" to choose another name, or None to
    cancel the save. Choose Another Name is the default, so a stray Return
    overwrites nothing; every dismissal is Cancel."""
    box = QMessageBox(parent)
    box.setWindowTitle("Macro name in use")
    box.setIcon(QMessageBox.Question)
    # The title is typed by the user, so it must not render as markup.
    box.setTextFormat(Qt.PlainText)
    box.setText(f'A macro called "{title}" already exists.')
    box.setInformativeText("Replace it with these steps, or choose another name?")
    replace = box.addButton("Replace", QMessageBox.DestructiveRole)
    rename = box.addButton("Choose Another Name", QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(rename)
    box.setEscapeButton(cancel)
    box.exec_()
    clicked = box.clickedButton()
    if clicked is replace:
        return "replace"
    if clicked is rename:
        return "rename"
    return None


def show_macro_title_taken(parent, title: str) -> None:
    """Say a rename was refused because another macro is already called
    `title`. OK only: the old title stays."""
    box = QMessageBox(parent)
    box.setWindowTitle("Macro name in use")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    box.setText(f'Another macro is already called "{title}".')
    box.setInformativeText("Choose a different name. The macro keeps its old one.")
    box.setStandardButtons(QMessageBox.Ok)
    box.exec_()


def ask_macro_rename(parent, current: str) -> str | None:
    """Ask for a macro's new title, starting from `current`. The trimmed
    title, or None on Cancel or a blank answer, both of which keep the old
    one."""
    title, accepted = QInputDialog.getText(
        parent, "Rename macro", "New name for this macro:", text=current
    )
    title = title.strip()
    if not accepted or not title:
        return None
    return title


def confirm_replace_favourites(
    parent, name: str, old_count: int, new_count: int, *, import_hint: bool = True
) -> bool:
    """Whether loading `name` may replace the current favourites. Favourites
    have no undo, so only Replace answers yes and Cancel is the default.
    `import_hint` False drops the Import Colours suggestion, for a stock set,
    which has no import path."""
    box = QMessageBox(parent)
    box.setWindowTitle("Replace favourites?")
    box.setIcon(QMessageBox.Question)
    # A file name is the user's own text, so it must not render as markup.
    box.setTextFormat(Qt.PlainText)
    old = f"{old_count} favourite{'' if old_count == 1 else 's'}"
    new = f"{new_count} colour{'' if new_count == 1 else 's'}"
    box.setText(f"Replace your {old} with the {new} in {name}?")
    hint = " Import Colours adds to them instead." if import_hint else ""
    box.setInformativeText(f"Favourites have no undo.{hint}")
    replace = box.addButton("Replace", QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec_()
    return box.clickedButton() is replace


def confirm_clear_favourites(parent, count: int) -> bool:
    """Whether to empty the `count` favourites. Favourites have no undo, so
    only Clear answers yes and Cancel is the default."""
    box = QMessageBox(parent)
    box.setWindowTitle("Clear favourites?")
    box.setIcon(QMessageBox.Question)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"Clear your {count} favourite{'' if count == 1 else 's'}?")
    box.setInformativeText(
        "Favourites have no undo. Save Favourites As can keep a copy first."
    )
    clear = box.addButton("Clear", QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec_()
    return box.clickedButton() is clear


def confirm_favourite_save_losses(parent, name: str, format_name: str, losses) -> bool:
    """Whether to save the favourites to `name` as `format_name` although
    the format cannot keep what `losses` lists. Asked before writing, so
    Cancel, the default, leaves no file behind."""
    box = QMessageBox(parent)
    box.setWindowTitle("Save anyway?")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"Saving the favourites to {name} as {format_name} will not keep everything.")
    box.setInformativeText(
        "\n".join(losses) + "\n\nA Paint.NET palette (.txt) keeps every colour exactly."
    )
    box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
    box.setDefaultButton(QMessageBox.Cancel)
    return box.exec_() == QMessageBox.Save


def confirm_overwrite(parent, path) -> bool:
    """Whether to replace the existing file at `path`, for a name that only
    gained its extension after the file dialog, which therefore never asked."""
    box = QMessageBox(parent)
    box.setWindowTitle("Replace file?")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    box.setText(f"{Path(path).name} already exists. Replace it?")
    box.setInformativeText(str(path))
    box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    box.setDefaultButton(QMessageBox.No)
    return box.exec_() == QMessageBox.Yes


def confirm_replace_many(parent, names: list[str]) -> bool:
    """Whether a batch save may replace the existing files `names`, asked
    once for the whole batch. Only Save proceeds."""
    count = len(names)
    shown = "\n".join(names[:SAVE_ALL_SHOWN])
    if count > SAVE_ALL_SHOWN:
        shown += f"\n...and {count - SAVE_ALL_SHOWN} more"
    box = QMessageBox(parent)
    box.setWindowTitle("Replace files?")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    noun = "file already exists" if count == 1 else "files already exist"
    box.setText(f"{count} {noun}. Replace {'it' if count == 1 else 'them'}?")
    box.setInformativeText(shown)
    box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
    box.setDefaultButton(QMessageBox.Cancel)
    return box.exec_() == QMessageBox.Save


def show_batch_problems(parent, text: str) -> None:
    """The one OK box a batch save ends with when anything did not land."""
    box = QMessageBox(parent)
    box.setWindowTitle("Save Batch As")
    box.setIcon(QMessageBox.Warning)
    box.setTextFormat(Qt.PlainText)
    box.setText(text)
    box.setStandardButtons(QMessageBox.Ok)
    box.exec_()


def confirm_delete_macro(parent, title: str) -> bool:
    """Whether to delete the macro called `title`. Its file is removed, with
    no undo, so every answer that is not Yes is No."""
    box = QMessageBox(parent)
    box.setWindowTitle("Delete macro?")
    box.setIcon(QMessageBox.Question)
    # The title is typed by the user, so `<b>x</b>` must not render as markup.
    box.setTextFormat(Qt.PlainText)
    box.setText(f'Delete the macro "{title}"?')
    box.setInformativeText("This cannot be undone.")
    box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    box.setDefaultButton(QMessageBox.No)
    return box.exec_() == QMessageBox.Yes
