"""SVG import, headless: the declared-size probe against resvg's own sizing,
the one-side render, the size cap, refusals and text encodings.

`resvg_py` is a runtime requirement, so nothing here skips without it.
"""

from __future__ import annotations

import io
import sys
import time

import numpy as np
import pytest
import resvg_py
from PIL import Image

from daubed.core.geometry import Size
from daubed.core.layer import PixelKind
from daubed.io import formats, svg_doc
from daubed.io.svg_doc import SvgError, SvgSize

NS = 'xmlns="http://www.w3.org/2000/svg"'
RECT = '<rect x="2" y="1" width="30" height="10" fill="red"/>'


def _svg(tmp_path, text: str, name: str = "drawing.svg", encoding: str = "utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return path


def _natural(path) -> Size:
    """resvg's own natural size for `path`, the oracle the probe must equal."""
    png = bytes(resvg_py.svg_to_bytes(svg_path=str(path), dpi=96))
    with Image.open(io.BytesIO(png)) as img:
        return Size(*img.size)


# ----------------------------------------------------------------------
# Declared size
# ----------------------------------------------------------------------
# Each case is a rule the probe reproduces; the expected size is resvg's
# measured answer, and the test checks the probe against resvg as well, so a
# resvg upgrade that changes a rule turns this red rather than the prefill
# silently drifting.
DECLARED = {
    "px": (f'<svg {NS} width="40px" height="20px"/>', (40, 20)),
    # Half up, where Python's round() goes to even: 10.5 is 11, not 10.
    "unitless, rounded half up": (f'<svg {NS} width="10.5" height="10.49"/>', (11, 10)),
    # The `dpi=96` control: resvg's default of 0 makes this an invalid size.
    "mm": (f'<svg {NS} width="10mm" height="5mm"/>', (38, 19)),
    "pt": (f'<svg {NS} width="30pt" height="15pt"/>', (40, 20)),
    "in": (f'<svg {NS} width="1in" height="0.5in"/>', (96, 48)),
    "pc and em": (f'<svg {NS} width="2pc" height="1em"/>', (32, 16)),
    "exponent": (f'<svg {NS} width="1.2e1" height="8"/>', (12, 8)),
    "percent of viewBox": (f'<svg {NS} width="50%" height="100%" viewBox="0 0 30 10"/>', (15, 10)),
    "viewBox only": (f'<svg {NS} viewBox="0,0,30,7"/>', (30, 7)),
    "width only takes the viewBox aspect": (
        f'<svg {NS} width="60" viewBox="0 0 30 10"/>',
        (60, 20),
    ),
    "height only takes the viewBox aspect": (
        f'<svg {NS} height="60" viewBox="0 0 30 10"/>',
        (180, 60),
    ),
    "percent width, missing height": (f'<svg {NS} width="50%" viewBox="0 0 30 10"/>', (15, 5)),
    "empty, nothing declared": (f"<svg {NS}/>", (100, 100)),
    # From here the content decides: no usable viewBox and not two absolute
    # lengths, so resvg sizes by the content's extent from the origin.
    "content, nothing declared": (f"<svg {NS}>{RECT}</svg>", (32, 11)),
    "content, width only": (f'<svg {NS} width="40">{RECT}</svg>', (32, 11)),
    "content, invalid viewBox": (f'<svg {NS} viewBox="0 0 -30 10">{RECT}</svg>', (32, 11)),
    "content, padded width": (f'<svg {NS} width=" 12 " height="8">{RECT}</svg>', (32, 11)),
    "content, large": (f'<svg {NS}><rect width="5000" height="300"/></svg>', (5000, 300)),
    "content, small": (f'<svg {NS}><rect width="3" height="3"/></svg>', (3, 3)),
    "content, tall": (f'<svg {NS}><rect width="7" height="900"/></svg>', (7, 900)),
    # Past the refinement render's side, where an estimate was off by one.
    "content, inexact past 2048": (
        f'<svg {NS}><rect width="3001" height="1999"/></svg>',
        (3001, 1999),
    ),
    # Thinner than 1024:1, which the aspect render cannot resolve.
    "content, thin": (f'<svg {NS}><rect width="5000" height="4"/></svg>', (5000, 4)),
    "content, thinner than 1024:1": (
        f'<svg {NS}><rect width="9000" height="0.5"/></svg>',
        (9000, 1),
    ),
    # An overflowing length is no length at all, not an error.
    "overflowing width counts as missing": (
        f'<svg {NS} width="1e400" height="10">{RECT}</svg>',
        (32, 11),
    ),
    "overflowing viewBox counts as missing": (
        f'<svg {NS} viewBox="0 0 1e400 10">{RECT}</svg>',
        (32, 11),
    ),
    # A side under half a pixel still renders, as one pixel.
    "sub-pixel side rounds up to 1": (f'<svg {NS} width="100" height="0.4"/>', (100, 1)),
    "prefixed root": (
        '<svg:svg xmlns:svg="http://www.w3.org/2000/svg" width="12" height="8"/>',
        (12, 8),
    ),
    # resvg renders a root with no namespace, so the probe accepts it too.
    "no xmlns": ('<svg width="12" height="8"/>', (12, 8)),
}


@pytest.mark.parametrize("case", sorted(DECLARED))
def test_the_declared_size_is_resvgs_natural_size(tmp_path, case):
    text, expected = DECLARED[case]
    path = _svg(tmp_path, text)
    assert _natural(path) == Size(*expected)
    assert svg_doc.declared_size(path) == Size(*expected)
    info = svg_doc.size_info(path)
    assert info.drawn == info.fitted == Size(*expected)
    # The render too: without `dpi=96`, resvg refuses the physical units.
    assert svg_doc.load(path).size == Size(*expected)


def test_an_over_cap_declared_size_fits_and_loads_at_the_cap(tmp_path):
    """Revert the fit in `_fitted` and the declared width is 100000. The load
    renders 10000x1, so nothing large is allocated either way."""
    path = _svg(tmp_path, f'<svg {NS} width="100000" height="10"/>')
    info = svg_doc.size_info(path)
    assert info.drawn == Size(100000, 10)
    assert info.fitted == Size(svg_doc.MAX_SIDE, 1)
    assert svg_doc.load(path).size == Size(svg_doc.MAX_SIDE, 1)


@pytest.fixture
def renders(monkeypatch):
    """The size of every render the codec asks resvg for, in order."""
    sizes = []
    real = svg_doc._render

    def recording(text, resources_dir, **fit):
        png = real(text, resources_dir, **fit)
        sizes.append(svg_doc._png_size(png))
        return png

    monkeypatch.setattr(svg_doc, "_render", recording)
    return sizes


def test_an_over_cap_content_sized_drawing_is_sized_without_a_large_render(
    tmp_path, renders
):
    """The content-sized probe never renders at the natural size first: every
    render it asks for stays small, and the result is fitted to the cap."""
    path = _svg(tmp_path, f'<svg {NS}><rect width="123457" height="1234"/></svg>')
    info = svg_doc.size_info(path)
    assert info.precision == "about"
    assert abs(info.drawn.w - 123457) <= 10 and abs(info.drawn.h - 1234) <= 10
    assert info.fitted.w == svg_doc.MAX_SIDE
    assert abs(info.fitted.h - 100) <= 2
    assert max(w * h for w, h in renders) <= 2048 * 2048 * 1.01


def test_an_over_cap_drawing_whose_refinement_is_full_size_is_measured_from_it(
    tmp_path,
):
    """20000x100 brackets past the exact limit but within the refinement's
    area, so the refinement runs at zoom 1. Revert keeping its PNG and the
    rung's 1/16 render is taken for the drawing: 1250x6, "exact"."""
    path = _svg(tmp_path, f'<svg {NS}><rect width="20000" height="100"/></svg>')
    info = svg_doc.size_info(path)
    assert (info.drawn, info.precision) == (Size(20000, 100), "exact")
    assert svg_doc.load(path).size == Size(svg_doc.MAX_SIDE, 50)


def test_an_estimated_drawing_loads_its_long_side_as_a_square_box(
    tmp_path, monkeypatch
):
    """30000x30001 is near enough square for the estimate to call it wide,
    and resvg would then make it 10000x10001. Revert the box and the load
    passes a width alone."""
    path = _svg(tmp_path, f'<svg {NS}><rect width="30000" height="30001"/></svg>')
    info = svg_doc.size_info(path)
    assert info.precision == "about"
    tiny = svg_doc._render(f'<svg {NS} width="2" height="2"/>', str(tmp_path))
    fits = []
    monkeypatch.setattr(
        svg_doc, "_render", lambda text, resources_dir, **fit: fits.append(fit) or tiny
    )
    svg_doc.load(path)
    assert fits == [{"width": svg_doc.MAX_SIDE, "height": svg_doc.MAX_SIDE}]


def test_a_huge_content_sized_drawing_never_renders_past_4096_square(tmp_path, renders):
    """resvg clamps each side to 2^32, so the ladder's first rung (2^-20)
    renders at most 4096x4096; nothing after it may be larger."""
    path = _svg(tmp_path, f'<svg {NS}><rect width="1e12" height="1e12"/></svg>')
    info = svg_doc.size_info(path)
    assert info.precision == "about"
    assert info.fitted == Size(svg_doc.MAX_SIDE, svg_doc.MAX_SIDE)
    assert max(w * h for w, h in renders) <= 4096 * 4096


def test_a_content_sized_line_too_thin_to_measure_is_bounded_and_fits(
    tmp_path, renders
):
    """Past 65536:1 no bounded zoom render can show the length, so it is
    reported as at least that, which is past the cap either way. Revert the
    thin-box branch and the ladder's zoom-1 rung renders 100000x1; at 1e9 that
    is a 4 GB allocation, which resvg answers by aborting the process."""
    path = _svg(tmp_path, f'<svg {NS}><rect width="100000" height="1"/></svg>')
    info = svg_doc.size_info(path)
    assert (info.drawn, info.precision) == (Size(65536, 1), "over")
    assert info.fitted == Size(svg_doc.MAX_SIDE, 1)
    assert max(w for w, _h in renders) <= 65536
    assert svg_doc.load(path).size == Size(svg_doc.MAX_SIDE, 1)


# ----------------------------------------------------------------------
# Rendering at one side
# ----------------------------------------------------------------------
def test_the_driven_side_comes_back_exactly_on_a_non_integer_aspect(tmp_path):
    """Passing resvg both sides fits a 30:7 drawing asked for 100x23 to 99x23,
    so the codec passes only the driven one. Revert to passing both (the
    other from the aspect) and the width comes back 99."""
    path = _svg(tmp_path, f'<svg {NS} viewBox="0 0 30 7"/>')
    assert svg_doc.load(path, size=SvgSize(width=100)).size.w == 100
    assert svg_doc.load(path, size=SvgSize(height=23)).size.h == 23


# Drawings whose undriven side `SvgSizeInfo` must predict to the pixel, with
# driven sides chosen where a simpler rule goes wrong: 30:7 at width 100 is
# 24, where round(100 * 7 / 30) is 23; a 1.4x10 viewBox scales as 1x10; and
# 7289x5217 at width 3743 is 2680 in float32, where float64 says 2679.
PREDICTED = {
    "30:7": (f'<svg {NS} width="30" height="7"/>', [1, 7, 100, 999, 4321]),
    "fractional natural": (f'<svg {NS} viewBox="0 0 1.4 10"/>', [1, 3, 999]),
    "rounded natural": (f'<svg {NS} width="10.6" height="3.3"/>', [1, 1000, 9999]),
    "float32 order": (f'<svg {NS} width="7289" height="5217"/>', [3743, 5852]),
    "tall": (f'<svg {NS} width="7" height="3000"/>', [1, 2, 23]),
    "content-sized": (
        f'<svg {NS}><rect width="3001" height="1999"/></svg>',
        [1, 100, 2977],
    ),
}


def test_the_size_info_predicts_resvgs_undriven_side_exactly(tmp_path):
    """Every prediction against resvg's own render, both sides driven in
    turn, reporting every miss. Revert `_ceil_scaled` to `round(side /
    aspect)` and most of the table fails."""
    misses = []
    for name, (text, sides) in PREDICTED.items():
        path = _svg(tmp_path, text, f"{name}.svg")
        info = svg_doc.size_info(path)
        for side in sides:
            for size in (SvgSize(width=side), SvgSize(height=side)):
                predicted = info.size_for(size)
                if max(predicted.w, predicted.h) > svg_doc.MAX_SIDE:
                    continue
                fit = {"width": size.width} if size.width else {"height": size.height}
                png = bytes(resvg_py.svg_to_bytes(svg_path=str(path), dpi=96, **fit))
                actual = svg_doc._png_size(png)
                if (predicted.w, predicted.h) != actual:
                    misses.append((name, size, predicted, actual))
    assert misses == []


def test_a_size_whose_rounded_aspect_passes_the_cap_is_refused_before_rendering(
    tmp_path, renders
):
    """A 1.4x10 viewBox scales as 1x10, so width 1400 is 14000 tall, which an
    aspect of 1:7.14 would put at 10000."""
    path = _svg(tmp_path, f'<svg {NS} viewBox="0 0 1.4 10"/>')
    with pytest.raises(SvgError, match="14000 pixels tall"):
        svg_doc.load(path, size=SvgSize(width=1400))
    assert renders == []


def test_a_render_over_the_cap_is_refused_from_its_header_before_decoding(
    tmp_path, monkeypatch
):
    """The backstop for an estimated size: whatever resvg returns is checked
    before Pillow decodes it. Revert the header check and Pillow, not this
    codec, reports the doctored file."""
    path = _svg(tmp_path, f'<svg {NS} width="4" height="4"/>')
    real = svg_doc._render

    def oversized(text, resources_dir, **fit):
        png = bytearray(real(text, resources_dir, **fit))
        png[16:20] = (svg_doc.MAX_SIDE + 1).to_bytes(4, "big")
        return bytes(png)

    monkeypatch.setattr(svg_doc, "_render", oversized)
    with pytest.raises(SvgError, match="over the"):
        svg_doc.load(path)


# ----------------------------------------------------------------------
# The measurement carried from the prompt to the load
# ----------------------------------------------------------------------
CONTENT = f'<svg {NS}><rect width="301" height="199" fill="red"/></svg>'


def test_a_load_after_size_info_reuses_the_measurement_and_the_render(
    tmp_path, renders
):
    """A content-sized drawing is measured by several renders; the load after
    the prompt repeats none of them, and at the default size not even the
    final one. Revert the cache and the load renders as many again."""
    path = _svg(tmp_path, CONTENT)
    svg_doc.size_info(path)
    sizing = len(renders)
    assert sizing >= 2
    assert svg_doc.load(path).size == Size(301, 199)
    assert len(renders) == sizing

    svg_doc.size_info(path)
    del renders[:]
    assert svg_doc.load(path, size=SvgSize(width=30)).size == Size(30, 20)
    assert renders == [(30, 20)]


def test_the_kept_measurement_is_used_once_and_only_for_the_same_file(
    tmp_path, renders
):
    path = _svg(tmp_path, CONTENT)
    svg_doc.size_info(path)
    sizing = len(renders)
    svg_doc.load(path)
    del renders[:]
    svg_doc.load(path)
    assert len(renders) == sizing  # taken by the first load

    svg_doc.size_info(path)
    path.write_text(f'<svg {NS}><rect width="40" height="20"/></svg>')
    assert svg_doc.load(path).size == Size(40, 20)

    svg_doc.size_info(path)
    svg_doc.release_cached()
    del renders[:]
    svg_doc.load(path)
    assert len(renders) == sizing


def test_a_render_is_a_single_truecolour_layer_with_real_alpha(tmp_path):
    path = _svg(
        tmp_path,
        f'<svg {NS} width="20" height="20">'
        '<rect x="5" y="5" width="10" height="10" fill="#ff0000"/></svg>',
    )
    doc = svg_doc.load(path)
    assert doc.kind is PixelKind.RGBA8
    assert len(doc.layers) == 1
    pixels = doc.layers[0].pixels
    assert tuple(pixels[10, 10]) == (255, 0, 0, 255)
    assert pixels[0, 0, 3] == 0


def test_a_script_cannot_ask_for_an_other_side_over_the_cap(tmp_path):
    """The dialog bounds each box by the other side; a direct call is checked
    in the codec, before resvg is asked for a 1000x10000-plus canvas."""
    path = _svg(tmp_path, f'<svg {NS} viewBox="0 0 1 10"/>')
    with pytest.raises(SvgError, match="pixels tall"):
        svg_doc.load(path, size=SvgSize(width=1001))
    assert svg_doc.load(path, size=SvgSize(width=1000)).size == Size(1000, 10000)


def test_an_svg_size_names_exactly_one_side_within_the_cap():
    with pytest.raises(ValueError):
        SvgSize()
    with pytest.raises(ValueError):
        SvgSize(width=10, height=10)
    with pytest.raises(ValueError):
        SvgSize(width=svg_doc.MAX_SIDE + 1)
    with pytest.raises(ValueError):
        SvgSize(height=0)


def test_the_size_info_bounds_each_side_by_the_other():
    info = svg_doc.SvgSizeInfo(Size(10, 100))
    assert info.max_height == svg_doc.MAX_SIDE
    assert info.max_width == svg_doc.MAX_SIDE // 10
    assert info.height_for(info.max_width) <= svg_doc.MAX_SIDE
    assert info.height_for(info.max_width + 1) > svg_doc.MAX_SIDE


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "this is not XML at all",
        '<?xml version="1.0"?><html><body/></html>',
        # `svg` by its local name only: resvg renders nothing from either.
        '<svg xmlns="http://example.com/other" width="12" height="8"/>',
        '<o:svg xmlns:o="http://example.com/other" width="12" height="8"/>',
        # Not a size resvg accepts.
        f'<svg {NS} width="100" height="0"/>',
        f'<svg {NS} width="-5" height="10"/>',
        f'<svg {NS} width="1e39" height="10"/>',
    ],
    ids=[
        "not XML",
        "root not svg",
        "foreign default namespace",
        "foreign prefixed namespace",
        "zero side",
        "negative side",
        "past float32",
    ],
)
def test_a_file_that_is_not_an_svg_drawing_is_refused_before_rendering(
    tmp_path, text, renders
):
    """Refused before the prompt, not after it. Revert the namespace check
    and a foreign `svg` root is sized, prompted for, then fails in resvg."""
    path = _svg(tmp_path, text)
    with pytest.raises(SvgError):
        svg_doc.size_info(path)
    assert renders == []
    with pytest.raises(SvgError):
        svg_doc.load(path)


def test_an_unreadable_path_is_an_svg_error_not_an_os_error(tmp_path):
    """The window's prompt branch relies on this never raising anything else."""
    with pytest.raises(SvgError):
        svg_doc.declared_size(tmp_path / "missing.svg")
    folder = tmp_path / "folder.svg"
    folder.mkdir()
    with pytest.raises(SvgError):
        svg_doc.declared_size(folder)


def test_a_file_over_the_byte_limit_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(svg_doc, "MAX_BYTES", 64)
    text = f'<svg {NS} width="2" height="2"/>'
    fits = _svg(tmp_path, text.ljust(64), "fits.svg")
    over = _svg(tmp_path, text.ljust(65), "over.svg")
    assert svg_doc.declared_size(fits) == Size(2, 2)
    with pytest.raises(SvgError, match="too large"):
        svg_doc.declared_size(over)


def test_an_entity_expansion_bomb_is_refused_quickly(tmp_path):
    entities = '<!ENTITY a "aaaaaaaaaa">' + "".join(
        f'<!ENTITY {chr(98 + i)} "{("&" + chr(97 + i) + ";") * 10}">' for i in range(9)
    )
    path = _svg(
        tmp_path,
        f'<?xml version="1.0"?><!DOCTYPE svg [{entities}]>'
        f'<svg {NS} width="12" height="8"><text>&j;</text></svg>',
    )
    start = time.monotonic()
    with pytest.raises(SvgError):
        svg_doc.load(path)
    assert time.monotonic() - start < 5


def test_text_the_declared_encoding_cannot_decode_is_refused_by_the_decode(tmp_path):
    """The bad byte sits after the root start tag, where expat (which stops
    there) never sees it, so only `_decode` can refuse it."""
    path = tmp_path / "drawing.svg"
    path.write_bytes(
        b'<?xml version="1.0" encoding="us-ascii"?>'
        + f'<svg {NS} width="2" height="2">'.encode()
        + b"<title>caf\xe9</title></svg>"
    )
    with pytest.raises(SvgError, match="could not be decoded as us-ascii"):
        svg_doc.load(path)


@pytest.mark.parametrize("real_encoding", ["utf-8", "shift_jis"])
def test_a_declared_multibyte_encoding_expat_refuses_still_opens(
    tmp_path, real_encoding
):
    """expat refuses a declared Shift_JIS outright, whatever the bytes are.
    Revert the retry in `_root` and both cases are 'not a readable SVG'."""
    path = tmp_path / "drawing.svg"
    path.write_bytes(
        (
            '<?xml version="1.0" encoding="Shift_JIS"?>'
            f'<svg {NS} width="12" height="8"><title>絵</title>{RECT}</svg>'
        ).encode(real_encoding)
    )
    assert svg_doc.load(path).size == Size(12, 8)


def test_utf8_text_under_a_wrong_single_byte_declaration_decodes_as_utf8():
    """A Latin-1 declaration over UTF-8 bytes is the common mislabel, and
    resvg reads only UTF-8 anyway; real Latin-1 is not valid UTF-8."""
    body = '<svg><title>café</title></svg>'
    assert "café" in svg_doc._decode(body.encode("utf-8"), "ISO-8859-1")
    assert "café" in svg_doc._decode(body.encode("latin-1"), "ISO-8859-1")


def test_without_resvg_a_load_refuses_with_a_sentence_and_sizing_still_works(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "resvg_py", None)
    path = _svg(tmp_path, f'<svg {NS} width="30" height="10"/>')
    assert svg_doc.declared_size(path) == Size(30, 10)
    with pytest.raises(SvgError, match="resvg_py"):
        svg_doc.load(path)


# ----------------------------------------------------------------------
# Real-world shapes
# ----------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["ISO-8859-1", "UTF-16"])
def test_a_declared_non_utf8_encoding_loads(tmp_path, encoding):
    text = (
        f'<?xml version="1.0" encoding="{encoding}"?>'
        f'<svg {NS} width="12" height="8"><title>café</title>{RECT}</svg>'
    )
    path = _svg(tmp_path, text, encoding=encoding.lower())
    assert svg_doc.load(path).size == Size(12, 8)


def test_an_illustrator_style_internal_subset_entity_loads(tmp_path):
    path = _svg(
        tmp_path,
        '<?xml version="1.0"?><!DOCTYPE svg ['
        '<!ENTITY ns_svg "http://www.w3.org/2000/svg">]>'
        '<svg xmlns="&ns_svg;" width="12" height="8"/>',
    )
    assert svg_doc.load(path).size == Size(12, 8)


def test_a_linked_image_resolves_beside_the_file(tmp_path):
    texture = np.array(
        [[[255, 0, 0, 255], [0, 255, 0, 255]], [[0, 0, 255, 255], [255, 255, 0, 255]]],
        dtype=np.uint8,
    )
    Image.fromarray(texture, "RGBA").save(tmp_path / "texture.png")
    path = _svg(
        tmp_path,
        f'<svg {NS} xmlns:xlink="http://www.w3.org/1999/xlink" width="2" height="2">'
        '<image xlink:href="texture.png" width="2" height="2" '
        'image-rendering="optimizeSpeed"/></svg>',
    )
    assert np.array_equal(svg_doc.load(path).layers[0].pixels, texture)


# ----------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------
def test_svg_is_read_through_dispatch_and_never_written(tmp_path):
    path = _svg(tmp_path, f'<svg {NS} width="3" height="2"/>')
    assert formats.load_any(path).size == Size(3, 2)
    assert formats.load_any(path, size=SvgSize(width=6)).size == Size(6, 4)
    assert not formats.is_writable(path)
    with pytest.raises(formats.ReadOnlyFormatError, match="rasterising"):
        formats.save_any(formats.load_any(path), tmp_path / "out.svg")
    assert formats.ensure_extension(tmp_path / "sprite.svg", "") == tmp_path / "sprite.svg.daub"
