"""Text Rendering's Sharp: glyphs on whole pixels at their kerned positions,
then a steeper coverage ramp, from `SHARP_MIN_SIZE` up; Smooth below it."""

from __future__ import annotations

import os

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.text_render import BUILTIN_FACE, FontFace, layout, render

SAMPLE = "Hamburgefonstiv 0123 Wg"


def _partial_share(coverage: np.ndarray) -> float:
    inked = np.count_nonzero(coverage >= 0.1)
    return np.count_nonzero((coverage > 0.1) & (coverage < 0.9)) / inked


def _iou(a: np.ndarray, b: np.ndarray, threshold: float) -> float:
    a, b = a >= threshold, b >= threshold
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


@pytest.mark.parametrize("size", [8, 11])
def test_sharp_below_its_minimum_size_is_smooth_byte_for_byte(size):
    assert size < text_render.SHARP_MIN_SIZE
    sharp, sharp_offset = render(SAMPLE, BUILTIN_FACE, size, rendering="sharp")
    smooth, smooth_offset = render(SAMPLE, BUILTIN_FACE, size, rendering="smooth")
    assert sharp_offset == smooth_offset
    np.testing.assert_array_equal(sharp, smooth)


@pytest.mark.parametrize("size", [12, 16, 48])
def test_sharp_has_fewer_partial_pixels_than_smooth_and_keeps_every_glyph(size):
    """Crisper (fewer partial pixels), but no glyph thinned, lost or merged:
    ink mass within 10% and overlap with Smooth's ink at least 0.9 at both
    thresholds. Revert: return Smooth's coverage for Sharp (red)."""
    sharp, sharp_offset = render(SAMPLE, BUILTIN_FACE, size, rendering="sharp")
    smooth, smooth_offset = render(SAMPLE, BUILTIN_FACE, size, rendering="smooth")
    assert sharp_offset == smooth_offset and sharp.shape == smooth.shape
    assert _partial_share(sharp) < 0.85 * _partial_share(smooth)
    assert 0.9 <= sharp.sum() / smooth.sum() <= 1.1
    assert _iou(sharp, smooth, 0.25) >= 0.9
    assert _iou(sharp, smooth, 0.5) >= 0.9


def test_sharp_keeps_solid_ink_and_empty_pixels_where_they_were():
    sharp, _ = render(SAMPLE, BUILTIN_FACE, 16, rendering="sharp")
    smooth, _ = render(SAMPLE, BUILTIN_FACE, 16, rendering="smooth")
    assert np.all(sharp[smooth == 1.0] == 1.0)
    assert np.all(sharp[smooth == 0.0] == 0.0)


def test_sharp_per_line_coverage_is_the_block_s_own_pixels():
    laid_out = layout("Hi\nthere", BUILTIN_FACE, 16, rendering="sharp", line_spacing=8)
    for line in laid_out.lines:
        ink = line.ink
        np.testing.assert_array_equal(
            line.coverage, laid_out.coverage[ink.y : ink.bottom, ink.x : ink.right]
        )


def test_sharp_with_underline_keeps_the_rule_solid():
    coverage, _ = render("Hi", BUILTIN_FACE, 16, rendering="sharp", underline=True)
    assert np.any(np.all(coverage == 1.0, axis=1))


@pytest.mark.parametrize(
    "text",
    ["Hi\n", "Hi\n\nthere", "\n", " ", "H"],
    ids=["trailing", "blank", "only", "space", "one"],
)
@pytest.mark.parametrize(
    "options", [{}, {"letter_spacing": 3}, {"underline": True}], ids=["plain", "spaced", "ruled"]
)
def test_sharp_lays_out_empty_and_one_character_lines(text, options):
    """Return while typing leaves an empty line. Revert: snap even an empty
    line (red, `min()` of nothing)."""
    laid_out = layout(text, BUILTIN_FACE, 16, rendering="sharp", **options)
    assert len(laid_out.lines) == text.count("\n") + 1
    render(text, BUILTIN_FACE, 16, rendering="sharp", **options)


def _dejavu_sans() -> FontFace | None:
    for directory in ("/usr/share/fonts", "/usr/local/share/fonts"):
        for root, _dirs, filenames in os.walk(directory):
            if "DejaVuSans.ttf" in filenames:
                return FontFace("DejaVu Sans", "Book", os.path.join(root, "DejaVuSans.ttf"))
    return None


#: Filtered at collection, never skipped: the built-in face has no kerning
#: to test, so a machine without DejaVu Sans runs none of this.
_KERNED = [pytest.param(face, id="dejavu-sans") for face in (_dejavu_sans(),) if face]


@pytest.mark.parametrize("face", _KERNED)
def test_sharp_starts_each_glyph_at_its_kerned_pen_position_rounded(face):
    """"AV" kerns about -3 px at 48 px, so drawing V at the unkerned
    `getlength("A")` puts it whole pixels right of where this expects.
    Revert: snap `getlength(line[:i])` instead (red)."""
    from PIL import Image, ImageDraw, ImageFont

    coverage, offset = render("AV", face, 48, rendering="sharp")
    font = ImageFont.truetype(face.path, 48)
    kerned = font.getlength("AV", "L") - font.getlength("V", "L")
    assert abs(kerned - font.getlength("A", "L")) >= 2
    image = Image.new("L", coverage.shape[::-1], 0)
    draw = ImageDraw.Draw(image)
    draw.fontmode = "L"
    draw.text((-offset.x, -offset.y), "A", fill=255, font=font)
    draw.text((-offset.x + round(kerned), -offset.y), "V", fill=255, font=font)
    expected = np.asarray(image, dtype=np.float32) / 255.0
    expected = np.clip((expected - 0.5) * text_render.SHARP_CONTRAST + 0.5, 0.0, 1.0)
    np.testing.assert_array_equal(coverage, expected.astype(np.float32))
