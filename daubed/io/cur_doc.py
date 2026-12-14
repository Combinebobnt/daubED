"""Document <-> CUR bridge: `ico_doc` with the cursor flag set.

**A module of its own only because `refusal(doc)` is asked without the path,
and `losses` sees it only to read the file being replaced**, never to decide
what kind of file to write. So the extension is what picks the answer, and the
two extensions answer differently: an icon loses a document's sprite offsets,
while a cursor keeps them as its hotspot. Everything else, reading included,
is `ico_doc`'s, and reading still takes cursor-ness from the file rather than
from this extension.
"""

from __future__ import annotations

import os

from daubed.core.document import Document
from daubed.io import ico_doc

EXTENSION = ".cur"
FORMAT_NAME = "Windows cursor"

#: Written as well as read, so `save`, `losses` and `refusal` below are part
#: of the contract `io/formats.py` enforces.
WRITABLE = True

#: As `ico_doc`'s: a save over a multi-size cursor names the sizes it removes.
LOSSES_READ_TARGET = True


def load(path: str | os.PathLike) -> Document:
    """Read a `.cur` (or any icon container) file's largest image."""
    return ico_doc.load(path)


def losses(doc: Document, *, target: str | os.PathLike | None = None) -> tuple[str, ...]:
    """What saving `doc` to a `.cur` (at `target`, if given) would not carry
    across. Empty means nothing."""
    return ico_doc.losses_for_target(doc, cursor=True, target=target)


def refusal(doc: Document) -> str | None:
    """Why `doc` cannot be saved to a `.cur` at all, or None."""
    return ico_doc.refusal_for_target(doc, cursor=True)


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a `.cur` file, atomically, with its offsets as the
    hotspot."""
    ico_doc.write_document(doc, path, cursor=True)
