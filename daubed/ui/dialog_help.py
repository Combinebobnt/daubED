"""A parameter dialog's **?** button and the popup it opens, explaining each
control in the user's terms.

**Shared by every kind of dialog.** The generated `OperationDialog`, the
hand-built Levels and Hue / Saturation dialogs and an addon's own dialog
(through `AddonHost.add_help_button`) all install it with one call, so the
button looks and behaves the same everywhere.

**A compact button in the dialog's own button box, with `HelpRole`.** The
title bar's `?` (`Qt.WindowContextHelpButtonHint`) is drawn by the window
manager and is missing on many X11 desktops. A plain `QPushButton` would take
the style's minimum push-button width, which pushed Levels past its width cap
(measured 507px against a 500px cap), so this is a `QToolButton`, sized to its
text.

**The popup is re-rendered on every click** from `entries`, which may be a
callable, so a field greyed since the last click shows its reason. It is
parented to the dialog and non-modal, so the dialog's own modality does not
block it, and it is closed when the dialog finishes: a parent `QDialog`
hiding leaves a visible child dialog on screen, and parameter dialogs are not
deleted after use.

**Everything shown is escaped.** An addon's labels and text are untrusted
display data, and both the popup (HTML) and `QToolTip` (which guesses rich
text) would otherwise render markup in them.
"""

from __future__ import annotations

import html
from typing import Callable, Iterable

from PyQt5.QtCore import QUrl
from PyQt5.QtWidgets import (
    QAbstractButton,
    QDialog,
    QDialogButtonBox,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
)

from daubed.core.options import (
    MAX_POOL_ENTRIES,
    MIN_POOL_ENTRIES,
    REMAP_LENGTH,
    BoolOption,
    ChoiceOption,
    FloatOption,
    IntOption,
    PoolOption,
    RemapOption,
    TextOption,
)
from daubed.ops.base import HelpEntry

#: The help button's text, tooltip and accessible name.
HELP_BUTTON_TEXT = "?"
HELP_BUTTON_TIP = "Explain each option"

#: The popup's largest opening size; past it, the text scrolls.
POPUP_MAX_WIDTH = 420
POPUP_MAX_HEIGHT = 480

#: The gap between the popup and the dialog it sits beside.
POPUP_GAP = 8

#: The link at the foot of the popup, and the URL it carries.
BOOK_LINK_TEXT = "More in Help Contents"
BOOK_LINK_URL = "daubed-help:book"

#: Shown for an entry with no text, which only an addon option can have.
NO_DESCRIPTION = "No description."

#: Shown in place of a default for a seed drawn fresh at every opening.
FRESH_SEED = "drawn fresh each time this opens"


def plain_title(title: str, fallback: str) -> str:
    """A menu title without its trailing ellipsis, for a sentence or heading."""
    return str(title or "").strip().rstrip(".").strip() or fallback


def option_tooltip(text: str) -> str:
    """`text` as a tooltip that shows exactly as written, markup and all.

    Escaped inside `<p>`, so `QToolTip` treats it as rich text and wraps a
    long sentence, unlike `main_window.plain_text_tooltip`, whose
    `white-space:pre` keeps a short message on one line. Empty in, empty out,
    so a field with nothing to say shows no tooltip box at all.
    """
    if not text:
        return ""
    return f"<p>{html.escape(text, quote=False)}</p>"


def _number(option, value) -> str:
    if isinstance(option, FloatOption):
        return f"{float(value):.{option.decimals}f}"
    return str(int(value))


def describe_value(option) -> str:
    """A schema option's range and default as one phrase ("1 to 100 px,
    default 2 px"), or "" for an option with neither worth stating."""
    if isinstance(option, (IntOption, FloatOption)):
        suffix = option.suffix
        span = f"{_number(option, option.minimum)} to {_number(option, option.maximum)}{suffix}"
        if isinstance(option, IntOption) and option.randomize_on_open:
            return f"{span}, {FRESH_SEED}"
        return f"{span}, default {_number(option, option.default)}{suffix}"
    if isinstance(option, ChoiceOption):
        labels = dict(option.choices)
        return f"default {labels.get(option.default, option.default)}"
    if isinstance(option, BoolOption):
        return f"default {'on' if option.default else 'off'}"
    if isinstance(option, PoolOption):
        return f"{MIN_POOL_ENTRIES} to {MAX_POOL_ENTRIES} entries, each weighted"
    if isinstance(option, TextOption):
        return f"up to {option.max_length} characters"
    if isinstance(option, RemapOption):
        return f"one target for each of the {REMAP_LENGTH} palette indices"
    return ""


def _normalised(entry) -> HelpEntry:
    if isinstance(entry, HelpEntry):
        return entry
    label, text = entry
    return HelpEntry(str(label), str(text))


def help_html(entries: Iterable, *, summary: str = "", page: str = "") -> str:
    """The popup's content: `summary`, then each entry as a bold label, its
    range and default, its text and any greyed reason, grouped under its
    section's heading, then the book link when `page` is set."""
    esc = lambda text: html.escape(str(text), quote=False)  # noqa: E731
    parts = []
    if summary:
        parts.append(f"<p>{esc(summary)}</p>")
    section = ""
    for entry in map(_normalised, entries):
        if entry.section != section:
            parts.append(f"<h3>{esc(entry.section)}</h3>" if entry.section else "<hr/>")
            section = entry.section
        lines = [f"<b>{esc(entry.label)}</b>"]
        detail = describe_value(entry.option) if entry.option is not None else ""
        if detail:
            lines.append(f"<span>({esc(detail)})</span>")
        body = f"<p>{' '.join(lines)}<br/>{esc(entry.text or NO_DESCRIPTION)}"
        if entry.reason:
            body += f"<br/><i>{esc(entry.reason)}</i>"
        parts.append(body + "</p>")
    if page:
        parts.append(f'<p><a href="{BOOK_LINK_URL}">{BOOK_LINK_TEXT}</a></p>')
    return "\n".join(parts)


class DialogHelpPopup(QDialog):
    """A read-only page of the dialog's help, with a Close button."""

    def __init__(self, parent, on_book: Callable[[], None]) -> None:
        super().__init__(parent)
        self._on_book = on_book
        self.browser = QTextBrowser()
        # Handled here: Qt's own handling would navigate the popup to a blank page.
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.anchorClicked.connect(self._on_anchor_clicked)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        buttons.button(QDialogButtonBox.Close).clicked.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.browser)
        layout.addWidget(buttons)

    def show_help(self, title: str, content: str) -> None:
        self.setWindowTitle(f"{title}: Help")
        self.browser.setHtml(content)
        # Mandatory: a `QTextBrowser` is a scroll area whose size hint is
        # small whatever it holds, so the popup is sized to its content here.
        document = self.browser.document()
        document.setTextWidth(POPUP_MAX_WIDTH - 40)
        height = int(document.size().height()) + 90
        self.resize(POPUP_MAX_WIDTH, min(POPUP_MAX_HEIGHT, max(160, height)))
        if not self.isVisible():
            self._place_beside_parent()
        self.show()
        self.raise_()
        self.activateWindow()

    def _place_beside_parent(self) -> None:
        """Beside the dialog it explains, right if it fits on the screen and
        left otherwise, rather than Qt's default of centred over it, which
        hides the very controls the popup describes.

        On a screen too narrow for either side it goes flush against the edge
        with more room, overlapping the dialog only as far as the screen
        forces. Clamping the left placement to the screen instead would put a
        dialog at the left edge entirely under its popup. The popup's frame is
        not known until it is first shown, so the dialog's own frame margins
        stand in for it: both get the same decorations."""
        parent = self.parentWidget()
        if parent is None or not parent.isVisible():
            return
        frame = parent.frameGeometry()
        screen = parent.screen().availableGeometry()
        width = self.width() + frame.width() - parent.width()
        height = self.height() + frame.height() - parent.height()
        right = frame.right() + 1 + POPUP_GAP
        left = frame.left() - POPUP_GAP - width
        if right + width - 1 <= screen.right():
            x = right
        elif left >= screen.left():
            x = left
        elif screen.right() - frame.right() >= frame.left() - screen.left():
            x = max(screen.left(), screen.right() + 1 - width)
        else:
            x = screen.left()
        y = max(screen.top(), min(frame.top(), screen.bottom() + 1 - height))
        self.move(x, y)

    def _on_anchor_clicked(self, url: QUrl) -> None:
        if url.toString() == BOOK_LINK_URL:
            self._on_book()


class DialogHelpButton(QToolButton):
    """The **?** button. Holds the dialog's one popup and any book opened
    from it, so both are reused across clicks and closed with the dialog."""

    def __init__(self, dialog, entries, *, title: str, summary: str, page: str, find: str):
        super().__init__()
        self.setText(HELP_BUTTON_TEXT)
        self.setToolTip(HELP_BUTTON_TIP)
        self.setStatusTip(HELP_BUTTON_TIP)
        self.setAccessibleName(HELP_BUTTON_TIP)
        self._dialog = dialog
        self._entries = entries
        self._title = title
        self._summary = summary
        self._page = page
        self._find = find
        #: Built on the first click, then reused.
        self.popup: DialogHelpPopup | None = None
        #: The book opened from the popup's link, parented to the dialog
        #: rather than the window: a modal dialog blocks input to the window.
        self.book = None
        self.clicked.connect(self.show_help)
        dialog.finished.connect(self._close_all)

    def current_entries(self) -> tuple[HelpEntry, ...]:
        entries = self._entries() if callable(self._entries) else self._entries
        return tuple(map(_normalised, entries))

    def show_help(self) -> None:
        if self.popup is None:
            self.popup = DialogHelpPopup(self._dialog, self.open_book)
        content = help_html(self.current_entries(), summary=self._summary, page=self._page)
        self.popup.show_help(self._title, content)

    def open_book(self) -> None:
        if not self._page:
            return
        if self.book is None:
            from daubed.ui.help_browser import HelpBrowserDialog

            self.book = HelpBrowserDialog(self._dialog)
        # Shown first: a hidden browser has no layout, so the jump could not
        # scroll, and showing it afterwards leaves the match on the last line.
        self.book.show()
        self.book.select_slug(self._page, find=self._find)
        self.book.raise_()
        self.book.activateWindow()

    def _close_all(self, _result: int = 0) -> None:
        if self.popup is not None:
            self.popup.close()
        if self.book is not None:
            # Dropped, not kept: parameter dialogs are not deleted after use,
            # and a book holds every help page.
            self.book.close()
            self.book.deleteLater()
            self.book = None


def install_help_button(
    dialog,
    button_box: QDialogButtonBox,
    entries,
    *,
    title: str,
    summary: str = "",
    page: str = "",
    find: str = "",
) -> QAbstractButton:
    """Add the **?** button to `button_box` and return it.

    `entries` is an iterable of `HelpEntry`s or `(label, text)` pairs, or a
    callable returning one, asked again on every click. `page` is a help book
    slug for the popup's "More in Help Contents" link (none when empty), and
    `find` the text the book scrolls to there.
    """
    button = DialogHelpButton(
        dialog, entries, title=title, summary=summary, page=page, find=find
    )
    button_box.addButton(button, QDialogButtonBox.HelpRole)
    return button


__all__ = [
    "DialogHelpButton",
    "DialogHelpPopup",
    "HELP_BUTTON_TIP",
    "describe_value",
    "help_html",
    "install_help_button",
    "option_tooltip",
    "plain_title",
]
