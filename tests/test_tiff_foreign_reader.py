"""Our TIFF bytes put in front of libtiff, through ImageMagick.

The rest of the suite's encode side is self-referential: it encodes, decodes
with this project's own decoder and compares in memory, so a systematic encoder
bug that the matching decoder mirrors passes everything. This closes that for
TIFF with a reader this project did not write.

**State its independence precisely.** ImageMagick and Pillow link the *same*
libtiff, so this is not a second independent TIFF implementation and must not
be described as one. What it is independent of is our encoder, which is the
whole of the self-referential problem: it puts our bytes in front of the
reference implementation every other tool in the pipeline also uses. It is also
the check that would have caught Pillow's own behaviour (measured against
Pillow 12.3.0, a 16-colour palette saved through it reads back here as 8-bit
with a 256-entry `ColorMap`), which is why the writer is this project's own.

**Assertions are on `-format '%z'` and the `Colormap entries:` line, never on
the verbose `Depth:` line.** That line reports colormap *precision*, not bit
depth: the same 4-bit file reads `4-bit` or `4/8-bit` depending on how large its
palette values are.

**Defined only where ImageMagick can read and write TIFF**, not skipped: a skip on a
machine without it would raise the suite's skip count for a reason nobody could
reconstruct later, so on such a machine these tests are simply not collected.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import numpy as np

from daubed.io.tiff_codec import TiffImage, encode
from tests import codec_probes

# The TIFF coder is the libtiff delegate, a build option, so the program alone promises nothing.
HAVE_IMAGEMAGICK = bool(
    shutil.which("identify") and codec_probes.imagemagick_lists("TIFF", "rw")
)

if HAVE_IMAGEMAGICK:

    def _identify(path, fmt: str) -> str:
        out = subprocess.run(
            ["identify", "-format", fmt, str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return out.stdout.strip()

    def _colormap_entries(path) -> int:
        out = subprocess.run(
            ["identify", "-verbose", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
        return int(re.search(r"Colormap entries: (\d+)", out).group(1))

    def _raw_rgba(path, shape) -> np.ndarray:
        out = subprocess.run(
            [codec_probes.imagemagick_convert(), str(path), "-depth", "8", "rgba:-"],
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout
        return np.frombuffer(out, dtype=np.uint8).reshape(shape + (4,))

    def _indexed(rows, depth, entries) -> TiffImage:
        pixels = np.array(rows, dtype=np.uint8)
        return TiffImage(
            width=pixels.shape[1],
            height=pixels.shape[0],
            bit_depth=depth,
            pixels=pixels,
            palette=bytes(v for e in entries for v in e),
        )

    def _expected_rgba(rows, entries) -> np.ndarray:
        lut = np.array([e + (255,) for e in entries], dtype=np.uint8)
        return lut[np.array(rows)]

    def test_libtiff_reads_four_bit_as_four_bit_with_a_sixteen_entry_colormap(tmp_path):
        entries = [(255, 0, 0), (0, 255, 0), (0, 0, 255)] + [(9, 9, 9)] * 13
        rows = [[0, 1, 2, 12], [3, 4, 5, 6]]
        path = tmp_path / "four.tif"
        path.write_bytes(encode(_indexed(rows, 4, entries)))

        assert _identify(path, "%z") == "4"
        assert _identify(path, "%[type]") == "Palette"
        assert _colormap_entries(path) == 16
        assert np.array_equal(_raw_rgba(path, (2, 4)), _expected_rgba(rows, entries))

    def test_libtiff_reads_eight_bit_and_one_bit_at_their_own_colormap_sizes(tmp_path):
        eight = tmp_path / "eight.tif"
        short = [(i * 40, 0, 255 - i) for i in range(5)]
        eight.write_bytes(encode(_indexed([[0, 1, 4]], 8, short)))
        assert _identify(eight, "%z") == "8"
        assert _colormap_entries(eight) == 256

        one = tmp_path / "one.tif"
        rows = [[0, 1, 1, 0, 1, 0, 0, 1, 1]]
        entries = [(10, 20, 30), (200, 210, 220)]
        one.write_bytes(encode(_indexed(rows, 1, entries)))
        assert _identify(one, "%z") == "1"
        assert _colormap_entries(one) == 2
        assert np.array_equal(_raw_rgba(one, (1, 9)), _expected_rgba(rows, entries))

    def test_libtiff_reads_a_multi_strip_rgba_file_with_declared_alpha(tmp_path):
        rng = np.random.default_rng(5)
        pixels = rng.integers(0, 256, size=(300, 200, 4), dtype=np.uint8)
        path = tmp_path / "rgba.tif"
        path.write_bytes(encode(TiffImage(200, 300, 32, pixels, None)))

        assert _identify(path, "%[type]") == "TrueColorAlpha"
        assert _identify(path, "%C") == "Zip"
        assert np.array_equal(_raw_rgba(path, (300, 200)), pixels)

    def test_libtiff_reads_an_rgb_file_as_opaque_truecolour(tmp_path):
        rng = np.random.default_rng(6)
        pixels = rng.integers(0, 256, size=(40, 50, 4), dtype=np.uint8)
        pixels[..., 3] = 255
        path = tmp_path / "rgb.tif"
        path.write_bytes(encode(TiffImage(50, 40, 24, pixels, None)))

        assert _identify(path, "%[type]") == "TrueColor"
        assert np.array_equal(_raw_rgba(path, (40, 50)), pixels)
