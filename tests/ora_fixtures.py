"""Hand-built OpenRaster containers for the reader tests.

Not a test module itself. Everything here writes the zip and the `stack.xml`
text directly, independent of `daubed.io.ora_doc`'s own writer, so the reader
is checked against a file it did not produce. Same reason `tests/tga_fixtures.py`
and `tests/png_fixtures.py` exist: a reader bug hiding behind a matching writer
bug makes a round trip tautological, and a round trip is most of what a
container format's tests would otherwise be.

The layer PNGs come from Pillow rather than from this project's own encoder,
for the same independence, and Pillow is already a dependency of the JPEG and
WebP codecs.
"""

from __future__ import annotations

import io
import zipfile

import numpy as np
from PIL import Image

MIMETYPE = "image/openraster"


def png_bytes(pixels: np.ndarray) -> bytes:
    """An RGBA PNG of `pixels`, through Pillow rather than `png_codec`."""
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels), mode="RGBA").save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


def solid(height: int, width: int, colour) -> np.ndarray:
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[:, :] = colour
    return pixels


def layer_xml(src: str, **attributes) -> str:
    """One `<layer>`, with only the attributes it is given.

    Attributes are omitted rather than defaulted so a fixture can leave one
    out and check what the reader assumes, which is the whole point of having
    the spec's defaults.
    """
    written = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attributes.items())
    return f'<layer src="{src}" {written}/>'


def stack_xml(w: int, h: int, layers: list[str]) -> str:
    """`stack.xml` from ready-made `<layer>` strings, topmost first."""
    body = "".join(layers)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<image w="{w}" h="{h}"><stack>{body}</stack></image>'
    )


def write_ora(
    path,
    stack: str,
    members: dict[str, bytes],
    *,
    mimetype: str | None = MIMETYPE,
    mimetype_first: bool = True,
    mimetype_stored: bool = True,
) -> None:
    """Assemble a container, with the arrangement of `mimetype` adjustable.

    The three keyword arguments are what let a fixture build the files a real
    reader has to refuse, rather than the tests only ever seeing well-formed
    ones.
    """
    entries: list[tuple[str, bytes, int]] = [("stack.xml", stack.encode(), zipfile.ZIP_DEFLATED)]
    entries += [(name, data, zipfile.ZIP_DEFLATED) for name, data in members.items()]
    if mimetype is not None:
        entry = (
            "mimetype",
            mimetype.encode(),
            zipfile.ZIP_STORED if mimetype_stored else zipfile.ZIP_DEFLATED,
        )
        entries.insert(0 if mimetype_first else len(entries), entry)

    with zipfile.ZipFile(path, "w") as zf:
        for name, data, compression in entries:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = compression
            zf.writestr(info, data)
