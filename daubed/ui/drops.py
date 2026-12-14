"""Turning a drag's payload into paths this program can open, or a picture it
can import directly.

The whole URL-decoding surface of drag-and-drop, kept as pure functions so
they are testable against a synthesized `QMimeData` with no window in play. Qt
types (`QMimeData`, `QUrl`, `QImage`) put this module's home in `ui/`; `core/`
and `io/` stay Qt-free by hard rule.
"""

from pathlib import Path

from PyQt5.QtGui import QImage

from daubed.io import formats


def droppable_paths(mime) -> list[Path]:
    """Local files in a drag whose extension a codec claims, in drag order.

    **Stricter than the Open dialog**, whose filter ends in "All files (*)",
    and deliberately so: a dialog selection is a considered choice the user
    can be shown an error about, whereas a drag is a gesture, and the right
    answer to a gesture the program cannot honour is the OS drawing a no-drop
    cursor rather than an error modal appearing after the fact.

    `QUrl.toLocalFile()` does the percent-decoding, so nothing here may strip
    a `file://` prefix by hand: a name containing a space arrives encoded and
    would survive as `%20`.
    """
    if not mime.hasUrls():
        return []
    paths = []
    for url in mime.urls():
        if not url.isLocalFile():
            continue
        local = url.toLocalFile()
        if not local:
            continue
        path = Path(local)
        if formats.extension_of(path) in formats.CODECS:
            paths.append(path)
    return paths


def dropped_image(mime) -> QImage | None:
    """The image a drag carries directly, when it carries no file we can open.

    A second, pure function rather than widening `droppable_paths`'s return
    type: an image payload has no path, and that function is typed to paths
    throughout its one caller.

    `QMimeData.imageData()` can hand back a `QPixmap` as easily as a `QImage`
    depending on what put it there, so the `QImage(...)` round trip below is
    deliberate rather than decorative: it normalises either into the one type
    this program's own pixel-block conversion (`image_to_block`) already
    expects, and `None` says plainly that nothing usable was in the payload.
    """
    if not mime.hasImage():
        return None
    image = QImage(mime.imageData())
    if image.isNull():
        return None
    return image
