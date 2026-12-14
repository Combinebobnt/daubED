"""Help > Help Contents: a topic tree beside a rendered Markdown view.

`pages=None` means `load_pages()`, so a test can inject a synthetic set with
no real `daubed/help/` directory involved - the same shape `ShortcutsDialog`
takes a bindings dict rather than reading `command_registry.defaults()`
itself.

**The tree is two levels: each page, and under it each of its `## `
sections** (`help_pages.sections_of`). A page stays one file and is cut at
render time, so every slug, cross-link and operation's `help_page` keeps
working while no single view is the whole of a long page. Selecting a page
shows its intro and a list of its sections; selecting a section shows that
section alone, ending in Previous / Next links that walk the whole tree in
order, across page boundaries.

**Section links are GitHub heading slugs** (`02-tools.md#tile-painting`),
so the same link also works on the `.md` file read anywhere else. An
unknown fragment lands on the page's own view rather than nowhere.

**Images are fitted to the view at render time.** Qt's Markdown importer
drops a raw `<img width=...>` entirely, so a page cannot size its own
picture; after each render, every image wider than the viewport is swapped
for a smooth-scaled copy that fits (aspect kept), and widening the dialog
brings back the original at full size. Resources resolve against the help
directory through `setSearchPaths`: without it an image is silently an empty
line.
"""

from __future__ import annotations

import html
import re

from PyQt5.QtCore import QEvent, QObject, Qt, QUrl
from PyQt5.QtGui import (
    QDesktopServices,
    QFont,
    QImage,
    QPalette,
    QPixmap,
    QTextCursor,
    QTextDocument,
    QTextFormat,
)
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QSplitter,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from daubed.ui import help_pages
from daubed.ui.help_pages import HelpPage, HelpSection, load_pages, sections_of

#: Every shipped page's own code spans are single backticks on one line
#: (`` `Ctrl+Z` ``, `` `.daub` ``); none use a fenced block, so this is the
#: one shape that needs handling.
_CODE_SPAN = re.compile(r"`([^`\n]+)`")

#: The inline Markdown characters a code span's text must not trigger.
_MARKDOWN_PUNCTUATION = re.compile(r"([\\*_~\[\]])")

#: Item data: `(page index, section index or None)`.
_ITEM_ROLE = Qt.UserRole

#: Heading of the generated section list on a page's own view.
IN_THIS_TOPIC = "In this topic"

#: Pixels kept clear beside a fitted image, so it never touches the scrollbar.
_IMAGE_SIDE_MARGIN = 8

#: Where a fitted image's format keeps the name of the file it was scaled from.
_SOURCE_PROPERTY = QTextFormat.UserProperty + 1


def _styled_markdown(body: str, palette: QPalette) -> str:
    """`body` with every code span turned into a styled `<span>`.

    **Qt 5.15's `setMarkdown()` drops inline code spans and fenced blocks
    entirely** - no monospace font, no background, indistinguishable from
    plain prose - reproduced in a bare `QTextDocument`, so it is a Qt
    limitation, not a daubED one. A raw `<span style="...">` survives its
    importer unchanged, unlike a bare `<code>` tag (stripped with no
    styling) or a multi-line `<pre>` (its block parser splits the lines
    into separate paragraphs), so this pre-processes the *source* markdown
    rather than replacing `setMarkdown()` with a full HTML pipeline: every
    other construct (headings, links, lists, emphasis) still renders
    through Qt's own parser unchanged.

    Colours come from `palette`, not a fixed pair, so a span still reads
    correctly against Dark's background.
    """
    background = palette.color(QPalette.Midlight).name()
    style = f'font-family:monospace; background-color:{background};'

    def replace(match: re.Match) -> str:
        # `quote=False`, and `>` left unescaped: Qt's markdown importer
        # mishandles a literal `&gt;` immediately inside a raw `<span>`,
        # hoisting it outside the tag and swallowing the space after it
        # (measured directly). `>` needs no escaping in HTML text content
        # anyway; only `<` and `&` are load-bearing here.
        escaped = html.escape(match.group(1), quote=False).replace("&gt;", ">")
        # A raw span's text is still parsed as Markdown: two `~` in one
        # paragraph strike through, and `__init__` loses its underscores.
        escaped = _MARKDOWN_PUNCTUATION.sub(r"\\\1", escaped)
        return f'<span style="{style}">{escaped}</span>'

    return _CODE_SPAN.sub(replace, body)


def _link_text(title: str) -> str:
    return _MARKDOWN_PUNCTUATION.sub(r"\\\1", title)


class _ResizeWatcher(QObject):
    """Calls `callback` whenever the watched viewport changes size or is shown.

    **Show counts as a size change.** On a dialog's first show the viewport
    gets its Resize at the full width, then the vertical scrollbar narrows it
    before it is marked visible, and Qt sends no second Resize for that, only
    the Show (measured under `xcb`; `offscreen` never narrows it). Without
    this the first view's images stayed fitted to the wider room, with a
    horizontal scrollbar.
    """

    def __init__(self, parent, callback) -> None:
        super().__init__(parent)
        self._callback = callback

    def eventFilter(self, watched, event) -> bool:
        if event.type() in (QEvent.Resize, QEvent.Show):
            self._callback()
        return False


class HelpBrowserDialog(QDialog):
    """A `QTreeWidget` of pages and their sections beside a `QTextBrowser`,
    both driven from the same `HelpPage` tuple."""

    def __init__(self, parent, pages: tuple[HelpPage, ...] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Help Contents")
        self._pages: tuple[HelpPage, ...] = pages if pages is not None else load_pages()
        self._split = [sections_of(page) for page in self._pages]
        self._fitting = False

        self._topics = QTreeWidget()
        self._topics.setHeaderHidden(True)
        self._topics.setColumnCount(1)
        self._items: list[QTreeWidgetItem] = []
        self._order: list[QTreeWidgetItem] = []
        for index, page in enumerate(self._pages):
            item = QTreeWidgetItem([page.title])
            item.setData(0, _ITEM_ROLE, (index, None))
            item.setToolTip(0, page.title)
            self._topics.addTopLevelItem(item)
            self._items.append(item)
            self._order.append(item)
            for number, section in enumerate(self._split[index][1]):
                child = QTreeWidgetItem([section.title])
                child.setData(0, _ITEM_ROLE, (index, number))
                child.setToolTip(0, section.title)
                item.addChild(child)
                self._order.append(child)
        self._topics.currentItemChanged.connect(self._on_topic_changed)

        self._browser = QTextBrowser()
        self._browser.setOpenLinks(False)
        self._browser.setOpenExternalLinks(False)
        self._browser.setSearchPaths([str(help_pages.help_directory())])
        self._browser.anchorClicked.connect(self._on_anchor_clicked)
        self._browser.viewport().installEventFilter(
            _ResizeWatcher(self, self._fit_images)
        )

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._topics)
        splitter.addWidget(self._browser)
        # A ratio, not pixels: wide enough for every page title unelided
        # beside the tree's indent, focus frame and scrollbar. The old
        # [280, 480] in a 760 dialog left 228px for a 231px title. Section
        # titles may elide (their tooltip holds the full text).
        splitter.setSizes([320, 500])

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Close).clicked.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        layout.addWidget(buttons)

        # Mandatory, not cosmetic: `QTextBrowser`/`QTreeWidget` are both
        # `QAbstractScrollArea`s with a small size hint, the same
        # `SettingsDialog`/`ShortcutsDialog` trap.
        self.resize(820, 560)

        if self._items:
            self._topics.setCurrentItem(self._items[0])

    def _page_index(self, slug: str) -> int | None:
        for index, page in enumerate(self._pages):
            if page.slug == slug:
                return index
        return None

    def _section_index(self, page_index: int, section_slug: str) -> int | None:
        for number, section in enumerate(self._split[page_index][1]):
            if section.slug == section_slug:
                return number
        return None

    def _item_for(self, page_index: int, section_index: int | None) -> QTreeWidgetItem:
        item = self._items[page_index]
        return item if section_index is None else item.child(section_index)

    def select_slug(self, slug: str, find: str = "") -> bool:
        """Show the page whose slug is `slug`. Returns whether one existed.

        With `find`, also select the first place on that page where `find`
        names a topic: a bold, whole-word, case-sensitive match that starts
        its paragraph or list item and is not a heading. That is how every
        page introduces an operation (`**Blur** softens...`), where a plain
        search lands on an earlier passing mention. The page's own view is
        searched first, then each section in order, so the first hit is the
        one a whole-page search would find. Nothing matching leaves the
        page's own view at its top.
        """
        index = self._page_index(slug)
        if index is None:
            return False
        page_item = self._items[index]
        if find:
            candidates = [page_item] + [
                page_item.child(n) for n in range(page_item.childCount())
            ]
            for item in candidates:
                # The change handler renders; rendering here and then
                # selecting would re-render over the match.
                self._topics.setCurrentItem(item)
                if self._find_topic(find):
                    return True
        self._topics.setCurrentItem(page_item)
        self._browser.moveCursor(QTextCursor.Start)
        return True

    def select_section(self, slug: str, section_slug: str) -> bool:
        """Show section `section_slug` of page `slug`. Returns whether that
        section exists; an unknown section still shows the page's own view."""
        index = self._page_index(slug)
        if index is None:
            return False
        number = self._section_index(index, section_slug)
        self._topics.setCurrentItem(self._item_for(index, number))
        return number is not None

    def current_location(self) -> tuple[str, str | None] | None:
        """`(page slug, section slug or None)` for what is shown now."""
        item = self._topics.currentItem()
        if item is None:
            return None
        index, number = item.data(0, _ITEM_ROLE)
        section = None if number is None else self._split[index][1][number].slug
        return self._pages[index].slug, section

    def _find_topic(self, text: str) -> bool:
        browser = self._browser
        browser.moveCursor(QTextCursor.Start)
        flags = QTextDocument.FindCaseSensitively | QTextDocument.FindWholeWords
        while browser.find(text, flags):
            cursor = browser.textCursor()
            block = cursor.block()
            # A selection's `charFormat` is its last character's, so the first
            # is read too: "Hue / **Saturation**" is not a bold introduction.
            first = QTextCursor(cursor.document())
            first.setPosition(cursor.selectionStart() + 1)
            if (
                cursor.charFormat().fontWeight() >= QFont.Bold
                and first.charFormat().fontWeight() >= QFont.Bold
                and cursor.selectionStart() == block.position()
                and block.blockFormat().headingLevel() == 0
            ):
                browser.ensureCursorVisible()
                # A quarter of the way down, not on the last visible line where
                # `ensureCursorVisible` leaves a match below the fold.
                bar = browser.verticalScrollBar()
                top = browser.cursorRect().top()
                bar.setValue(bar.value() + top - browser.viewport().height() // 4)
                return True
        browser.moveCursor(QTextCursor.Start)
        return False

    def _target(self, item: QTreeWidgetItem) -> str:
        index, number = item.data(0, _ITEM_ROLE)
        slug = self._pages[index].slug
        if number is None:
            return f"{slug}.md"
        return f"{slug}.md#{self._split[index][1][number].slug}"

    def _page_view(self, index: int) -> str:
        intro, sections = self._split[index]
        if not sections:
            return intro
        links = "\n".join(
            f"- [{_link_text(section.title)}]({self._target(self._item_for(index, n))})"
            for n, section in enumerate(sections)
        )
        return f"{intro.rstrip()}\n\n**{IN_THIS_TOPIC}**\n\n{links}\n"

    def _section_view(self, item: QTreeWidgetItem, section: HelpSection) -> str:
        position = self._order.index(item)
        parts = []
        if position > 0:
            before = self._order[position - 1]
            parts.append(f"Previous: [{_link_text(before.text(0))}]({self._target(before)})")
        if position + 1 < len(self._order):
            after = self._order[position + 1]
            parts.append(f"Next: [{_link_text(after.text(0))}]({self._target(after)})")
        nav = " · ".join(parts)
        if not nav:
            return section.body
        return f"{section.body.rstrip()}\n\n***\n\n{nav}\n"

    def _on_topic_changed(self, item: QTreeWidgetItem | None, _previous=None) -> None:
        if item is None:
            return
        index, number = item.data(0, _ITEM_ROLE)
        if number is None:
            item.setExpanded(True)
            body = self._page_view(index)
        else:
            body = self._section_view(item, self._split[index][1][number])
        self._browser.setMarkdown(_styled_markdown(body, self.palette()))
        self._fit_images()

    def _image(self, name: str) -> QImage | QPixmap | None:
        resource = self._browser.document().resource(
            QTextDocument.ImageResource, QUrl(name)
        )
        if isinstance(resource, (QImage, QPixmap)) and not resource.isNull():
            return resource
        return None

    def _fit_images(self) -> None:
        """Every image no wider than the viewport, aspect kept; one that fits
        is drawn at its own size.

        **A fitted image is a smooth-scaled copy, not the original drawn
        smaller**: the text engine draws a sized image nearest-neighbour,
        measured under `xcb` to match a nearest resize to 0.01 of a level,
        which leaves a window screenshot's text unreadable. The copy is
        registered under the source name plus `#fit` (one per image,
        replaced on every refit, so dragging the dialog wider does not pile
        up copies) and the source name kept in a format property."""
        if self._fitting:
            return
        document = self._browser.document()
        room = max(
            1,
            int(
                self._browser.viewport().width()
                - 2 * document.documentMargin()
                - _IMAGE_SIDE_MARGIN
            ),
        )
        changes = []
        block = document.begin()
        while block.isValid():
            fragments = block.begin()
            while not fragments.atEnd():
                fragment = fragments.fragment()
                char = fragment.charFormat()
                if char.isImageFormat():
                    image = char.toImageFormat()
                    source = image.stringProperty(_SOURCE_PROPERTY) or image.name()
                    original = self._image(source)
                    if original is not None and original.width() > 0:
                        width = min(original.width(), room)
                        height = round(original.height() * width / original.width())
                        name = source if width == original.width() else f"{source}#fit"
                        if (image.name(), image.width(), image.height()) != (name, width, height):
                            if name != source:
                                scaled = original.scaled(
                                    width, height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
                                )
                                if isinstance(scaled, QImage):
                                    scaled = QPixmap.fromImage(scaled)
                                document.addResource(
                                    QTextDocument.ImageResource, QUrl(name), scaled
                                )
                            image.setName(name)
                            image.setWidth(width)
                            image.setHeight(height)
                            image.setProperty(_SOURCE_PROPERTY, source)
                            changes.append((fragment.position(), fragment.length(), image))
                fragments += 1
            block = block.next()
        if not changes:
            return
        self._fitting = True
        try:
            cursor = QTextCursor(document)
            for position, length, image in changes:
                cursor.setPosition(position)
                cursor.setPosition(position + length, QTextCursor.KeepAnchor)
                cursor.setCharFormat(image)
        finally:
            self._fitting = False

    def _on_anchor_clicked(self, url: QUrl) -> None:
        """A link to a known page's `.md` stem selects that topic, and its
        `#fragment` that section (`#fragment` alone: the current page's); an
        `http(s)` link goes to the system browser; anything else is
        ignored. Qt's own default (attempt navigation, silently do
        nothing) is the worst of the three, so this is decided rather than
        inherited."""
        scheme = url.scheme()
        if scheme in ("http", "https"):
            QDesktopServices.openUrl(url)
            return
        if scheme:
            return
        stem = _stem_of(url)
        if not stem:
            location = self.current_location()
            if location is None:
                return
            stem = location[0]
        fragment = url.fragment()
        if fragment:
            self.select_section(stem, fragment)
        else:
            self.select_slug(stem)


def _stem_of(url: QUrl) -> str:
    """The filename stem a relative link's path names, e.g. `02-tools.md`
    or `02-tools` alike both resolve to `02-tools`."""
    path = url.path()
    name = path.rsplit("/", 1)[-1]
    if name.endswith(".md"):
        name = name[: -len(".md")]
    return name


__all__ = ["IN_THIS_TOPIC", "HelpBrowserDialog"]
