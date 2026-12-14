"""The probes that decide whether the ImageMagick and ffmpeg cross-checks are
defined. A probe that stops matching answers False everywhere, and those
tests then vanish from the run with no skip and no failure, so the parsers
are pinned on canned output and checked against the real programs where
they are installed. Always defined, never skipped."""

from __future__ import annotations

import shutil

import pytest

from tests import codec_probes as cp

IM6_ROWS = """\
   Format  Mode  Description
-------------------------------------------------------------------------------
     AVIF* HEIC      rw+   AV1 Image File Format (1.15.1)
      PNG* PNG       rw-   Portable Network Graphics (libpng 1.6.39)
     WEBP* WEBP      r--   WebP Image Format (libwebp 1.2.4)
"""

IM7_ROWS = """\
   Format  Module    Mode  Description
-------------------------------------------------------------------------------
     AVIF  HEIC      rw+   AV1 Image File Format (1.17.6)
      PNG  PNG       rw-   Portable Network Graphics (libpng 1.6.43)
"""

FFMPEG_ROWS = """\
Encoders:
 V..... = Video
 ------
 V....D libwebp_anim         libwebp WebP image (codec webp)
 V....D libwebp              libwebp WebP image (codec webp)
 V....D png                  PNG (Portable Network Graphics) image
"""


def test_the_format_parser_reads_imagemagick_6_and_7_rows():
    for listing in (IM6_ROWS, IM7_ROWS):
        assert cp.format_listing_has(listing, "AVIF", "rw")
        assert cp.format_listing_has(listing, "PNG", "r")
    assert cp.format_listing_has(IM6_ROWS, "WEBP", "r")
    assert not cp.format_listing_has(IM6_ROWS, "WEBP", "rw")
    assert not cp.format_listing_has(IM6_ROWS, "TIFF", "r")


def test_the_encoder_parser_matches_whole_names_only():
    assert cp.encoder_listing_has(FFMPEG_ROWS, "libwebp_anim")
    assert cp.encoder_listing_has(FFMPEG_ROWS, "libwebp")
    assert not cp.encoder_listing_has(FFMPEG_ROWS, "libweb")
    assert not cp.encoder_listing_has(FFMPEG_ROWS, "Video")


def test_an_installed_imagemagick_answers_the_probe():
    """PNG is built into every ImageMagick, so an installed `convert` the
    probe cannot read means the probe broke, not the codec. Windows' own
    `convert.exe` is the one `convert` that is rightly refused."""
    found = shutil.which("convert")
    if found and not cp.is_windows_own_program(found):
        assert cp.imagemagick_convert() is not None
        assert cp.imagemagick_lists("PNG", "rw")


@pytest.mark.parametrize(
    "path, system_root, refused",
    [
        (r"C:\Windows\System32\convert.exe", r"C:\Windows", True),
        (r"c:\windows\system32\CONVERT.EXE", r"C:\Windows", True),
        (r"C:\Program Files\ImageMagick-7.1.1-Q16\convert.exe", r"C:\Windows", False),
        (r"C:\Windows2\convert.exe", r"C:\Windows", False),
        (r"C:\Program Files\ImageMagick\convert.exe", None, True),
    ],
    ids=["system", "case-blind", "imagemagick", "sibling-of-root", "unknown-root"],
)
def test_windows_own_convert_is_judged_by_its_resolved_path(path, system_root, refused):
    """Never by running it: that `convert.exe` converts disk volumes."""
    assert cp.is_under_windows_root(path, system_root) is refused


def test_an_installed_ffmpeg_answers_the_probe():
    if shutil.which("ffmpeg"):
        assert cp.ffmpeg_encodes("png")
