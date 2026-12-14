"""Shape to coverage for words: the font machinery `tools/text.py` needs.

**Qt-free, like the rest of `core/`.** `QPainterPath`/`QFont` could rasterise
text, but a test enforces that `core/`, `io/`, `ops/` and `tools/` never
import PyQt5, which is what keeps the fidelity suite runnable headless.
Pillow answers this at the right layer instead: it is a hard runtime
dependency already, and its FreeType binding does real glyph shaping.

**`family=""` is the built-in-font sentinel, not a name a real font could
also have.** `font_index()` always puts `BUILTIN_FACE` first, so `families()`
always starts with `""`, and `face_for("", ...)` returns it directly rather
than through a lookup that could coincidentally miss. That is what lets a
stored family missing on this machine degrade to the built-in font through
`ChoiceOption.clamp`'s documented fallback rather than to an invalid value:
`clamp` falls back to a `ChoiceOption`'s own `default`, and `""` is exactly
that default.

Pillow is imported inside each function that needs it, matching
`io/png_codec.py`'s and `io/dds_codec.py`'s convention, not at module scope.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from daubed.core.geometry import Point, Rect

#: Platform font directories to scan, in `os.walk` order. A directory that
#: does not exist on this machine is skipped, never an error: most of these
#: apply to exactly one platform.
_FONT_DIRECTORIES: tuple[str, ...] = (
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.fonts"),
    os.path.expanduser("~/.local/share/fonts"),
    "/System/Library/Fonts",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
    "C:\\Windows\\Fonts",
    os.path.expanduser("~/AppData/Local/Microsoft/Windows/Fonts"),
)

_FONT_EXTENSIONS = (".ttf", ".otf")


@dataclass(frozen=True)
class FontFace:
    """One font file (or the built-in font), as `getname()` describes it.

    `path == ""` means Pillow's own built-in font: `BUILTIN_FACE` below is
    the only instance with an empty path, and `render` branches on that
    rather than on identity, so a reconstructed `FontFace(...)` with the same
    fields behaves the same way.
    """

    family: str
    style: str
    path: str
    face_index: int = 0


#: Always `font_index()`'s first entry, so the list is never empty and a
#: missing family always has somewhere safe to fall back to.
BUILTIN_FACE = FontFace(family="", style="Regular", path="", face_index=0)


@lru_cache(maxsize=1)
def font_index() -> tuple[FontFace, ...]:
    """Every font this machine can render text with, `BUILTIN_FACE` first.

    Lazy and process-cached: the scan only happens once, on first use, not at
    import time. A font file that fails to open is skipped rather than
    fatal, since a broken font on the machine must not stop the tool
    existing.
    """
    from PIL import ImageFont

    faces = [BUILTIN_FACE]
    seen_paths: set[str] = set()
    for directory in _FONT_DIRECTORIES:
        if not os.path.isdir(directory):
            continue
        for root, _dirs, filenames in os.walk(directory):
            for filename in filenames:
                if not filename.lower().endswith(_FONT_EXTENSIONS):
                    continue
                path = os.path.join(root, filename)
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                try:
                    font = ImageFont.truetype(path)
                    family, style = font.getname()
                except Exception:
                    continue
                faces.append(FontFace(family=family, style=style, path=path))
    return tuple(faces)


def families() -> tuple[str, ...]:
    """Distinct family names, `""` (the built-in font) first, the rest sorted
    case-insensitively with ties broken by the plain name.

    Sorted rather than in scan order so a combo's type-ahead reaches a family
    by its leading letters: a scan lists several hundred families in whatever
    order the directories happen to walk. `face_for` still keys on scan order.
    """
    named = {face.family for face in font_index()} - {""}
    return ("",) + tuple(sorted(named, key=lambda name: (name.casefold(), name)))


def _style_name(bold: bool, italic: bool) -> str:
    if bold and italic:
        return "Bold Italic"
    if bold:
        return "Bold"
    if italic:
        return "Italic"
    return "Regular"


def _candidates(family: str) -> tuple[FontFace, ...]:
    return tuple(face for face in font_index() if face.family == family)


#: Width words that mark a face as a family's narrow or wide cut. Matched as
#: substrings of the lowercased style, since names like "BoldOblique" carry
#: no spaces to split on.
_WIDTH_WORDS = ("condensed", "narrow", "compressed", "extended", "expanded", "wide")

#: Weight words other than plain and bold. A family's "Light" or "Black" cut is
#: picked only when no face of ordinary weight matches.
_OFF_WEIGHT_WORDS = (
    "light", "thin", "hairline", "black", "heavy", "demi", "semi", "extra", "ultra",
)

#: The names a family's upright, normal-weight face goes by, best first.
#: DejaVu calls it "Book" and the URW cuts "Roman", so "Regular" alone misses.
_PLAIN_WORDS = ("regular", "book", "normal", "roman", "medium")


def _is_bold(style: str) -> bool:
    return "bold" in style.lower()


def _is_italic(style: str) -> bool:
    lowered = style.lower()
    return "italic" in lowered or "oblique" in lowered


def _plainness(index: int, face: FontFace) -> tuple[int, int, int, int]:
    """Sort key: normal width first, then normal weight, then name, then scan order."""
    lowered = face.style.lower()
    plain_rank = next(
        (rank for rank, word in enumerate(_PLAIN_WORDS) if word in lowered),
        len(_PLAIN_WORDS),
    )
    return (
        any(word in lowered for word in _WIDTH_WORDS),
        any(word in lowered for word in _OFF_WEIGHT_WORDS),
        plain_rank,
        index,
    )


def _best(candidates: tuple[FontFace, ...], *, bold: bool, italic: bool) -> FontFace | None:
    """The plainest face whose weight and slant are exactly the ones asked for."""
    matching = [
        (index, face)
        for index, face in enumerate(candidates)
        if _is_bold(face.style) == bold and _is_italic(face.style) == italic
    ]
    if not matching:
        return None
    return min(matching, key=lambda pair: _plainness(*pair))[1]


def face_for(family: str, *, bold: bool, italic: bool) -> FontFace:
    """The real face for `family` in the requested weight/slant.

    Never synthesises bold or italic: a family with no matching file falls
    back as below, ending at its plain upright face, or to `BUILTIN_FACE` if
    the family itself is unknown here (including the `""` sentinel, always).

    Scan order decides nothing it does not have to. DejaVu Sans scans its
    condensed bold oblique file first and names its plain face "Book", so
    taking the first file, or the first one merely containing "bold", picks
    a condensed face nobody asked for. A face counts first when it is bold
    exactly when bold was asked for and slanted exactly when italic was, and
    among those the normal-width, normal-weight one wins.

    With no such face, Bold alone or Italic alone takes the family's bold
    slanted face next, so a family whose only bold file is "Bold Oblique"
    still draws bold when Bold is ticked; only then the plain upright face.
    """
    if not family:
        return BUILTIN_FACE
    candidates = _candidates(family)
    if not candidates:
        return BUILTIN_FACE
    wanted = _style_name(bold, italic)
    for face in candidates:
        if face.style == wanted:
            return face
    face = _best(candidates, bold=bold, italic=italic)
    if face is None and bold != italic:
        face = _best(candidates, bold=True, italic=True)
    if face is None and (bold or italic):
        face = _best(candidates, bold=False, italic=False)
    if face is None:
        face = min(enumerate(candidates), key=lambda pair: _plainness(*pair))[1]
    return face


def has_bold(family: str) -> bool:
    """Whether `family` has a real bold file, for the Text tool to derive on."""
    return any("bold" in face.style.lower() for face in _candidates(family))


def has_italic(family: str) -> bool:
    """`has_bold`'s sibling for the slant."""
    return any(
        "italic" in face.style.lower() or "oblique" in face.style.lower()
        for face in _candidates(family)
    )


_PILLOW_ALIGN = {"centre": "center"}

#: Extra pixels between neighbouring characters; negative pulls them together.
LETTER_SPACING_RANGE = (-16, 64)

#: The Text tool's Rendering choices, each on a Pillow `fontmode`: Hard is
#: binary coverage, Smooth Pillow's anti-aliased greyscale, and Sharp the
#: same greyscale drawn a glyph at a time on whole pixels, then steepened.
RENDERINGS = ("hard", "sharp", "smooth")
_FONTMODES = {"hard": "1", "sharp": "L", "smooth": "L"}

#: Below this size Sharp is Smooth: the steeper ramp thins 8-10 px stems
#: (overlap with Smooth's ink at coverage 0.25 fell to 0.85 at 8 px).
SHARP_MIN_SIZE = 12
#: Sharp's contrast factor about coverage 0.5; at 1.5 it leaves about 70% of
#: Smooth's partial pixels with ink mass within 3% at 12 px and up.
SHARP_CONTRAST = 1.5


def _fontmode(rendering: str) -> str:
    try:
        return _FONTMODES[rendering]
    except KeyError:
        raise ValueError(f"rendering must be one of {RENDERINGS}, not {rendering!r}") from None


def _is_sharp(rendering: str, size_px: int) -> bool:
    """Whether `rendering` draws Sharp's way at this size; below
    `SHARP_MIN_SIZE` a Sharp request is Smooth, byte for byte."""
    _fontmode(rendering)
    return rendering == "sharp" and size_px >= SHARP_MIN_SIZE


def _steepen(coverage: np.ndarray) -> np.ndarray:
    """Sharp's contrast curve about 0.5, so solid ink and empty stay put."""
    return np.clip((coverage - 0.5) * SHARP_CONTRAST + 0.5, 0.0, 1.0).astype(np.float32)


#: Pillow measures line positions and widths in this mode whatever the draw's
#: `fontmode`: `ImageText.Text` takes it from the "L" image it draws on.
_MEASURE_MODE = "L"


@dataclass(frozen=True)
class TextLine:
    """One laid-out line, in block pixels (the coverage's own coordinates).

    `box` is the line's metric box: from its pen start to the end of its
    advance across, and from its top to top plus ascent plus descent down,
    whatever the glyphs ink, so it can reach past the block (the first
    line's top usually sits above the block's first inked row), and
    neighbouring boxes overlap where the descent exceeds the line step.
    `coverage` is this line drawn alone (float32 0..1), sitting at `ink` in
    the block.
    """

    box: Rect
    ink: Rect
    coverage: np.ndarray


@dataclass(frozen=True)
class TextLayout:
    """A per-line layout: the whole block as `render` returns it, plus each
    line's boxes and its own coverage."""

    coverage: np.ndarray
    offset: Point
    lines: tuple[TextLine, ...]


def _load_font(face: FontFace, size_px: int):
    from PIL import ImageFont

    if face.path:
        return ImageFont.truetype(face.path, size_px, index=face.face_index)
    return ImageFont.load_default(size=size_px)


def _line_origins(
    font, lines: list[str], xy, align: str, spacing, letter_spacing: int = 0
) -> list[tuple]:
    """Each line's pen origin (anchor "la"), computed as Pillow 12.3's
    `ImageText.Text._split` does, operation for operation, so the float
    positions (and the subpixel start each draw takes from them) agree.
    Lines align by their spaced advances, which with no letter spacing are
    Pillow's own widths exactly (`getlength` plus zero)."""
    if len(lines) == 1:
        return [(xy[0], xy[1])]
    step = font.getbbox("A", _MEASURE_MODE)[3] + 0 + spacing
    widths = [_advance(font, line, letter_spacing) for line in lines]
    max_width = max(widths)
    origins = []
    top = xy[1]
    for width in widths:
        left = xy[0]
        difference = max_width - width
        if align == "left":
            pass
        elif align == "center":
            left += difference / 2.0
        elif align == "right":
            left += difference
        else:
            raise ValueError('align must be "left", "center" or "right"')
        origins.append((left, top))
        top += step
    return origins


def _char_xs(font, line: str, x, letter_spacing: int) -> list:
    """Where each character of `line` starts when spaced: its unspaced pen
    position plus `letter_spacing` per character before it."""
    return [
        x + font.getlength(line[:i], _MEASURE_MODE) + i * letter_spacing
        for i in range(len(line))
    ]


def _snapped_xs(font, line: str, x, letter_spacing: int) -> list[int]:
    """Sharp's character starts: each one's kerned pen position (the line's
    length through it, less its own advance), plus the spacing, rounded to a
    whole pixel. `getlength(line[:i])` would drop the kern before `i`."""
    return [
        round(
            x
            + font.getlength(line[: i + 1], _MEASURE_MODE)
            - font.getlength(ch, _MEASURE_MODE)
            + i * letter_spacing
        )
        for i, ch in enumerate(line)
    ]


def _glyph_xs(font, line: str, x, letter_spacing: int, snap: bool):
    """Where each character is drawn on its own, or None when the line is one
    `draw.text` call (unspaced and not snapped, one character unsnapped, or
    an empty line, which has no character to place)."""
    if snap and line:
        return _snapped_xs(font, line, x, letter_spacing)
    if letter_spacing == 0 or len(line) < 2:
        return None
    return _char_xs(font, line, x, letter_spacing)


def _advance(font, line: str, letter_spacing: int) -> float:
    return font.getlength(line, _MEASURE_MODE) + max(0, len(line) - 1) * letter_spacing


def wrap(text: str, face: FontFace, size_px: int, width, *, letter_spacing: int = 0) -> str:
    """`text` with spaces turned into newlines so each line fits `width`
    pixels, greedily, one hard line at a time.

    A space breaks only when it is the last of its run and a word follows it
    on the same hard line, so a trailing space never breaks and the extra
    spaces of a run hang at the end of the line above. A break replaces the
    space rather than inserting, so the result is exactly as long as `text`
    and every index means the same character in both: a caret index needs no
    mapping. A line breaks before a word only when the line through that word
    (its trailing spaces dropped) would be wider than `width` and the line
    already holds a word, so a word wider than `width` sits alone and
    overflows.
    """
    if " " not in text:
        return text
    font = _load_font(face, size_px)
    out = list(text)
    at = 0
    for line in text.split("\n"):
        candidates = [
            i
            for i in range(len(line) - 1)
            if line[i] == " " and line[i + 1] != " "
        ]
        start = 0
        for number, space in enumerate(candidates):
            end = candidates[number + 1] if number + 1 < len(candidates) else len(line)
            through = line[start:end].rstrip(" ")
            if line[start:space].strip(" ") and _advance(font, through, letter_spacing) > width:
                out[at + space] = "\n"
                start = space + 1
        at += len(line) + 1
    return "".join(out)


#: How far along the widest line's advance the click sits, by Align.
_ANCHOR_SHARE = {"left": 0.0, "centre": 0.5, "center": 0.5, "right": 1.0}


def align_share(align: str) -> float:
    """How far across a line Align puts its reference point: 0 for left,
    0.5 for centre, 1 for right. `anchor_shift` places the widest line by it,
    and a box of set width places its reference point by it too."""
    return _ANCHOR_SHARE[align]


def anchor_shift(
    text: str, face: FontFace, size_px: int, *, align: str = "left", letter_spacing: int = 0
) -> int:
    """How many pixels left of the click a block's pen origin sits, so the
    click is the left edge, centre or right edge of the widest line's spaced
    advance as `align` says: 0 for left, so a left placement never moves.
    Whole pixels, floored, so the block keeps landing on the pixel grid."""
    if text == "" or align == "left":
        return 0
    font = _load_font(face, size_px)
    widest = max(_advance(font, line, letter_spacing) for line in text.split("\n"))
    return math.floor(widest * align_share(align))


def _metrics(font) -> tuple[int, int]:
    """Ascent and descent; a bitmap font without them reads as all ascent."""
    try:
        return font.getmetrics()
    except AttributeError:
        return font.getbbox("A")[3], 0


def _rule_rows(font, size_px: int, y, *, underline: bool, strikethrough: bool) -> list:
    """`(top, bottom)` row spans of a line's underline and strikethrough. No
    font table is read (Pillow exposes none), so the metrics are derived from
    the size and the descent."""
    ascent, descent = _metrics(font)
    baseline = math.floor(y) + ascent
    thickness = max(1, round(size_px / 14))
    rows = []
    if underline:
        top = baseline + max(1, descent // 2)
        rows.append((top, top + thickness))
    if strikethrough:
        top = baseline - round(0.3 * size_px)
        rows.append((top, top + thickness))
    return rows


def _line_bbox(font, size_px, line, x, y, *, letter_spacing, underline, strikethrough, snap):
    """The float ink bbox of one line at pen origin `(x, y)`, as Pillow's
    `get_bbox` reports it when unspaced and unruled."""
    xs = _glyph_xs(font, line, x, letter_spacing, snap)
    if xs is None:
        parts = [font.getbbox(line, _MEASURE_MODE)]
        shifts = [x]
    else:
        parts = [font.getbbox(ch, _MEASURE_MODE) for ch in line]
        shifts = xs
    left = min(part[0] + shift for part, shift in zip(parts, shifts))
    top = min(part[1] for part in parts) + y
    right = max(part[2] + shift for part, shift in zip(parts, shifts))
    bottom = max(part[3] for part in parts) + y
    advance = _advance(font, line, letter_spacing)
    if advance > 0:
        for row_top, row_bottom in _rule_rows(
            font, size_px, y, underline=underline, strikethrough=strikethrough
        ):
            left, right = min(left, math.floor(x)), max(right, math.ceil(x + advance))
            top, bottom = min(top, row_top), max(bottom, row_bottom)
    return left, top, right, bottom


def _draw_line(draw, font, size_px, line, x, y, *, letter_spacing, underline, strikethrough, snap):
    """One line at pen origin `(x, y)`: one `draw.text` call, or one per
    character when spaced or snapped, then its rules as solid fill."""
    xs = _glyph_xs(font, line, x, letter_spacing, snap)
    if xs is None:
        draw.text((x, y), line, fill=255, font=font)
    else:
        for ch, char_x in zip(line, xs):
            draw.text((char_x, y), ch, fill=255, font=font)
    advance = _advance(font, line, letter_spacing)
    if advance <= 0:
        return
    for row_top, row_bottom in _rule_rows(
        font, size_px, y, underline=underline, strikethrough=strikethrough
    ):
        draw.rectangle(
            (math.floor(x), row_top, math.ceil(x + advance) - 1, row_bottom - 1), fill=255
        )


def layout(
    text: str,
    face: FontFace,
    size_px: int,
    *,
    rendering: str = "hard",
    line_spacing: int = 0,
    align: str = "left",
    letter_spacing: int = 0,
    underline: bool = False,
    strikethrough: bool = False,
    _lines: bool = True,
) -> TextLayout:
    """`text` laid out line by line, with each line's boxes and coverage.
    (`_lines=False` skips the per-line part, for `render`, which drops it.)

    Lines sit where `multiline_text` puts them (its line step and its align
    offsets), each drawn by one `draw.text` call, so with no formatting the
    block is pixel for pixel `render`'s. Letter spacing draws one character
    at a time instead, at its unspaced pen position plus the spacing, which
    drops kerning across each pair (a glyph can shift a pixel). Underline and
    strikethrough are solid coverage, so a style pass treats them as ink.
    Sharp (from `SHARP_MIN_SIZE` up) also draws one character at a time, at
    its kerned position rounded to a whole pixel, then steepens the coverage.
    """
    if text == "":
        return TextLayout(np.zeros((0, 0), dtype=np.float32), Point(0, 0), ())

    from PIL import Image, ImageDraw

    align = _PILLOW_ALIGN.get(align, align)
    font = _load_font(face, size_px)
    lines = text.split("\n")
    sharp = _is_sharp(rendering, size_px)
    shape = dict(
        letter_spacing=letter_spacing,
        underline=underline,
        strikethrough=strikethrough,
        snap=sharp,
    )

    at_zero = _line_origins(font, lines, (0, 0), align, line_spacing, letter_spacing)
    boxes = [
        _line_bbox(font, size_px, line, x, y, **shape) for line, (x, y) in zip(lines, at_zero)
    ]
    left = math.floor(min(box[0] for box in boxes))
    top = math.floor(min(box[1] for box in boxes))
    right = math.ceil(max(box[2] for box in boxes))
    bottom = math.ceil(max(box[3] for box in boxes))
    width = max(1, right - left)
    height = max(1, bottom - top)
    fontmode = _fontmode(rendering)

    image = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(image)
    draw.fontmode = fontmode
    origins = _line_origins(font, lines, (-left, -top), align, line_spacing, letter_spacing)
    for line, (x, y) in zip(lines, origins):
        _draw_line(draw, font, size_px, line, x, y, **shape)
    coverage = np.asarray(image, dtype=np.float32) / 255.0
    if sharp:
        coverage = _steepen(coverage)
    if not _lines:
        return TextLayout(coverage, Point(left, top), ())

    ascent, descent = _metrics(font)
    laid_out = []
    for line, (x, y), box in zip(lines, origins, boxes):
        ink = Rect.from_bounds(
            math.floor(box[0]) - left,
            math.floor(box[1]) - top,
            math.ceil(box[2]) - left,
            math.ceil(box[3]) - top,
        ).intersect(Rect(0, 0, width, height))
        # Shifted down only, by whole rows, so each draw keeps its subpixel start.
        shift = ink.y if float(y).is_integer() else 0
        alone = Image.new("L", (width, max(1, ink.bottom - shift)), color=0)
        alone_draw = ImageDraw.Draw(alone)
        alone_draw.fontmode = fontmode
        _draw_line(alone_draw, font, size_px, line, x, y - shift, **shape)
        rows = np.asarray(alone, dtype=np.float32)[ink.y - shift : ink.bottom - shift]
        line_coverage = rows[:, ink.x : ink.right] / 255.0
        if sharp:
            line_coverage = _steepen(line_coverage)
        metric = Rect.from_bounds(
            math.floor(x),
            math.floor(y),
            math.ceil(x + _advance(font, line, letter_spacing)),
            math.floor(y) + ascent + descent,
        )
        laid_out.append(TextLine(box=metric, ink=ink, coverage=line_coverage))
    return TextLayout(coverage, Point(left, top), tuple(laid_out))


@dataclass(frozen=True)
class CaretLine:
    """Where a caret can sit on one line, relative to the block's pen origin
    before Align's shift (`anchor_shift`): `xs[i]` is the x of the position
    before the line's character `i`, the last one at the end of its advance;
    `start` is the line's first character's index in the whole text."""

    start: int
    xs: tuple[float, ...]
    top: int
    height: int


def caret_stops(
    text: str,
    face: FontFace,
    size_px: int,
    *,
    line_spacing: int = 0,
    align: str = "left",
    letter_spacing: int = 0,
) -> tuple[CaretLine, ...]:
    """Every caret position of `text`, measured with the line origins and
    character positions `layout` draws with, so a caret sits where the
    glyphs are. An empty text, or an empty line, has one stop at its pen
    origin, the font's ascent plus descent high."""
    font = _load_font(face, size_px)
    lines = text.split("\n")
    align = _PILLOW_ALIGN.get(align, align)
    origins = _line_origins(font, lines, (0, 0), align, line_spacing, letter_spacing)
    ascent, descent = _metrics(font)
    stops = []
    start = 0
    for line, (x, y) in zip(lines, origins):
        last = max(0, len(line) - 1)
        xs = tuple(
            x + font.getlength(line[:i], _MEASURE_MODE) + min(i, last) * letter_spacing
            for i in range(len(line) + 1)
        )
        stops.append(CaretLine(start, xs, math.floor(y), ascent + descent))
        start += len(line) + 1
    return tuple(stops)


def render(
    text: str,
    face: FontFace,
    size_px: int,
    *,
    rendering: str = "hard",
    line_spacing: int = 0,
    align: str = "left",
    letter_spacing: int = 0,
    underline: bool = False,
    strikethrough: bool = False,
    _per_line: bool = False,
) -> tuple[np.ndarray, Point]:
    """`text` set in `face` at `size_px`, as a `(h, w)` float32 coverage 0..1.

    The returned `Point` is the block's top-left relative to the anchor the
    user clicked: Pillow's own text bounding box, which may start left of or
    above the pen origin (italic overhang, a tall ascender), not `(0, 0)`.

    `rendering="hard"` sets Pillow's binary `fontmode`, so coverage is
    exactly `{0.0, 1.0}`; `"smooth"` takes the `"L"` fontmode, which gives a
    real greyscale ramp at the edges, and `"sharp"` is `layout`'s snapped,
    steepened ramp (Smooth below `SHARP_MIN_SIZE`). `stipple_mask`
    thresholds every kind the same way, since every Bayer cell is strictly
    between 0 and 1.

    An empty string returns an empty `(0, 0)` block rather than raising or
    measuring a one-line-high blank: there is nothing to place.

    `align` takes the text tool's stored spelling, `"centre"`, as well as
    Pillow's `"center"`: Pillow rejects the former, but only for text with
    more than one line, so a single-line test never sees it.

    With `letter_spacing`, `underline` and `strikethrough` all off this is
    one `multiline_text` call, unless Sharp applies; otherwise it is
    `layout`'s block. `_per_line` forces the layout with them off, for a test
    to hold the two routes pixel for pixel equal.
    """
    if text == "":
        return np.zeros((0, 0), dtype=np.float32), Point(0, 0)

    sharp = _is_sharp(rendering, size_px)
    if _per_line or sharp or letter_spacing or underline or strikethrough:
        laid_out = layout(
            text,
            face,
            size_px,
            rendering=rendering,
            line_spacing=line_spacing,
            align=align,
            letter_spacing=letter_spacing,
            underline=underline,
            strikethrough=strikethrough,
            _lines=False,
        )
        return laid_out.coverage, laid_out.offset

    from PIL import Image, ImageDraw

    align = _PILLOW_ALIGN.get(align, align)
    font = _load_font(face, size_px)

    scratch = ImageDraw.Draw(Image.new("L", (1, 1)))
    bbox = scratch.multiline_textbbox(
        (0, 0), text, font=font, spacing=line_spacing, align=align
    )
    # The default bitmap font (`ImageFont.load_default`) reports a float
    # bbox; every real FreeType face reports ints. Floor/ceil rather than a
    # plain `int()` truncation, so the block never comes out narrower than
    # the ink it has to hold.
    left, top = math.floor(bbox[0]), math.floor(bbox[1])
    right, bottom = math.ceil(bbox[2]), math.ceil(bbox[3])
    width = max(1, right - left)
    height = max(1, bottom - top)

    image = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(image)
    draw.fontmode = _fontmode(rendering)
    draw.multiline_text(
        (-left, -top), text, fill=255, font=font, spacing=line_spacing, align=align
    )

    coverage = np.asarray(image, dtype=np.float32) / 255.0
    return coverage, Point(left, top)


__all__ = [
    "BUILTIN_FACE",
    "CaretLine",
    "LETTER_SPACING_RANGE",
    "RENDERINGS",
    "FontFace",
    "TextLayout",
    "TextLine",
    "align_share",
    "anchor_shift",
    "caret_stops",
    "face_for",
    "families",
    "font_index",
    "has_bold",
    "has_italic",
    "layout",
    "render",
    "wrap",
]
