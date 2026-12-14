"""The zip preamble the two layered formats share: `.daub` and OpenRaster.

Both are a zip of one PNG per layer plus a manifest, and both put an
uncompressed `mimetype` member first so the file is identifiable from a fixed
offset without unzipping anything. That is the arrangement ODF and EPUB use,
and it is what lets `file(1)` sniff either. OpenRaster does not merely
recommend it: a reader that finds `mimetype` deflated, or behind another
member, is entitled to refuse the file, and GIMP and Krita both do, with a
message naming neither the cause nor the program that wrote it.

**Member timestamps are fixed rather than current**, so saving an unchanged
document twice produces identical bytes. A file that rewrites itself on every
save for no reason is a small version of the behaviour this program exists to
avoid.

**Only the container is shared here, never the layer encoding.** A `.daub`
stores an indexed layer as PNG colour type 3 carrying its own PLTE and tRNS,
and OpenRaster has no indexed mode at all, so one shared layer encoder would
need a flag that inverts its meaning at the exact point the two formats
differ. The overlap is the zip, not the pixels.
"""

from __future__ import annotations

import os
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from daubed.io.atomic import writing

#: See the module docstring on repeat saves.
FIXED_TIMESTAMP = (1980, 1, 1, 0, 0, 0)

#: The member every container here opens with.
MIMETYPE_MEMBER = "mimetype"


@contextmanager
def writing_zip(
    path: str | os.PathLike, mimetype: str
) -> Iterator[zipfile.ZipFile]:
    """Yield a zip that replaces `path` on a clean exit, `mimetype` written.

    The `ZipFile` is closed inside the `writing` block on purpose: that is
    what writes the central directory, and an archive without one is
    unreadable. Fsyncing and then moving a half-finished zip over the user's
    existing file would be the corruption the atomic write exists to prevent,
    arrived at from the other side.
    """
    with writing(Path(path)) as fh:
        with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as zf:
            stored = zipfile.ZipInfo(MIMETYPE_MEMBER, FIXED_TIMESTAMP)
            stored.compress_type = zipfile.ZIP_STORED
            zf.writestr(stored, mimetype)
            yield zf


def write_member(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    """One member, at the fixed timestamp.

    A `ZipInfo` built here carries its own `compress_type`, which defaults to
    stored, so these members go in uncompressed whatever the archive was
    opened with. That is what `.daub` has always written and it costs almost
    nothing either way: a member is a PNG, which is already deflated.
    """
    zf.writestr(zipfile.ZipInfo(name, FIXED_TIMESTAMP), data)


def read_mimetype(zf: zipfile.ZipFile) -> str | None:
    """What the archive declares itself to be, or `None` if it says nothing.

    Returned rather than checked here, so each format raises its own error
    naming its own format: "this is not a daubED document" and "this is not an
    OpenRaster image" are different sentences to whoever reads them.
    """
    try:
        return zf.read(MIMETYPE_MEMBER).decode("ascii", "replace").strip()
    except KeyError:
        return None
