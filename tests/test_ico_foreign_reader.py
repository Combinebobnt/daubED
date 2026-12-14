"""Our `.ico` and `.cur` bytes put in front of ImageMagick, a second reader
beside Pillow that shares no code with this project's encoder, and of
GdkPixbuf's thumbnailer where that is installed too.

**Defined only where ImageMagick is installed**, not skipped, for the reason
`test_tiff_foreign_reader.py` gives: a skip would move the suite's skip count.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import formats
from tests import codec_probes

#: ImageMagick's own `convert`, never Windows' volume converter of that name.
CONVERT = codec_probes.imagemagick_convert()
HAVE_IMAGEMAGICK = bool(shutil.which("identify") and CONVERT)

if HAVE_IMAGEMAGICK:

    def _identify(path) -> str:
        return subprocess.run(
            ["identify", "-format", "%m %w %h", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()

    def _raw_rgba(path, height, width) -> np.ndarray:
        out = subprocess.run(
            [CONVERT, str(path), "-depth", "8", "rgba:-"],
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout
        return np.frombuffer(out, dtype=np.uint8).reshape(height, width, 4)

    def _indexed_doc() -> Document:
        # Transparent index 5, not 0, and a width whose rows need padding.
        rgb = bytes(v for i in range(16) for v in (i * 15, 255 - i * 15, (i * 40) % 256))
        alphas = bytearray(b"\xff" * 16)
        alphas[5] = 0
        pixels = np.array([[(x + 3 * y) % 16 for x in range(9)] for y in range(3)], np.uint8)
        return Document(
            size=Size(9, 3),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="Background")],
            palette=Palette.from_rgb_bytes(rgb, bytes(alphas)),
            save_bit_depth=4,
            active_index=0,
        )

    def test_imagemagick_reads_an_indexed_icon_as_saved(tmp_path):
        doc = _indexed_doc()
        formats.save_any(doc, tmp_path / "a.ico")
        assert _identify(tmp_path / "a.ico") == "ICO 9 3"
        theirs = _raw_rgba(tmp_path / "a.ico", 3, 9)
        ours = doc.palette.lut_straight[doc.layers[0].pixels]
        assert (theirs[..., 3] == ours[..., 3]).all()
        opaque = ours[..., 3] > 0
        assert (theirs[opaque] == ours[opaque]).all()

    if shutil.which("gdk-pixbuf-thumbnailer"):

        def test_the_file_manager_thumbnailer_draws_a_saved_icon_as_saved(tmp_path):
            """GdkPixbuf's ICO loader, which is what a GNOME or MATE file
            manager draws an icon with, asked for the icon's own size so
            nothing is scaled."""
            from PIL import Image

            pixels = np.zeros((6, 8, 4), np.uint8)
            pixels[..., 0] = np.arange(8) * 30
            pixels[..., 1] = np.arange(6)[:, None] * 40
            pixels[..., 3] = [[255, 0, 128, 255, 7, 255, 255, 60]] * 6
            truecolour = Document(
                size=Size(8, 6),
                kind=PixelKind.RGBA8,
                layers=[Layer(pixels=pixels, name="Background")],
                active_index=0,
            )
            indexed = _indexed_doc()
            for doc, ours in (
                (indexed, indexed.palette.lut_straight[indexed.layers[0].pixels]),
                (truecolour, pixels),
            ):
                path = tmp_path / f"{doc.kind.name}.ico"
                thumbnail = tmp_path / f"{doc.kind.name}.png"
                formats.save_any(doc, path)
                subprocess.run(
                    [
                        "gdk-pixbuf-thumbnailer",
                        "-s", str(max(doc.size.w, doc.size.h)),
                        str(path), str(thumbnail),
                    ],
                    capture_output=True,
                    timeout=60,
                    check=True,
                )
                with Image.open(thumbnail) as image:
                    theirs = np.array(image.convert("RGBA"))
                assert theirs.shape == ours.shape
                assert (theirs[..., 3] == ours[..., 3]).all()
                shown = ours[..., 3] > 0
                assert (theirs[shown] == ours[shown]).all()

    def test_imagemagick_reads_a_thirty_two_bit_icon_as_saved(tmp_path):
        pixels = np.zeros((4, 5, 4), np.uint8)
        pixels[..., 0] = np.arange(5) * 50
        pixels[..., 2] = np.arange(4)[:, None] * 60
        pixels[..., 3] = [[255, 0, 128, 255, 7]] * 4
        doc = Document(
            size=Size(5, 4),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=pixels, name="Background")],
            active_index=0,
        )
        formats.save_any(doc, tmp_path / "a.ico")
        # Colour under alpha 0 is written black, for readers that draw through the mask.
        expected = pixels.copy()
        expected[expected[..., 3] == 0, :3] = 0
        assert (_raw_rgba(tmp_path / "a.ico", 4, 5) == expected).all()

    def test_imagemagick_reads_a_cursor_as_a_cursor_with_its_mask(tmp_path):
        """The outside check on an indexed cursor's AND mask, which Pillow's
        cursor reader does not apply."""
        doc = _indexed_doc()
        doc.offsets = Point(4, 1)
        formats.save_any(doc, tmp_path / "a.cur")
        assert _identify(tmp_path / "a.cur") == "CUR 9 3"
        theirs = _raw_rgba(tmp_path / "a.cur", 3, 9)
        ours = doc.palette.lut_straight[doc.layers[0].pixels]
        assert (theirs[..., 3] == ours[..., 3]).all()
        opaque = ours[..., 3] > 0
        assert (theirs[opaque] == ours[opaque]).all()
