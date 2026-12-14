"""Document <- SVG bridge. One direction only, and one time only: a drawing is
rasterised once, at a size chosen on import, into an ordinary single-layer
truecolour document. The vector data is gone after that, and SVG is never a
save target, so this is a read-only codec in the DDS shape (`WRITABLE = False`,
no `save`, no `losses`).

**Rendered by resvg, through the `resvg_py` binding, imported lazily.** `io/`
must not import PyQt5, which rules out QtSvg here, and the Qt-free batch entry
has to open an SVG too, so the renderer cannot be handed in from the UI side.
QtSvg is also SVG Tiny 1.2 only, where resvg covers static SVG 1.1 (filters,
CSS, masks). A missing package refuses this one format with `NO_RESVG`, never
the whole program.

**Facts about resvg 0.48 this module is written against, all measured:**

- **`dpi=96` is always passed.** The binding's default of 0 makes every
  physical unit zero, so `width="10mm"` raised "SVG has an invalid size"
  where at 96 dpi it gives 38x19.
- **Every size resvg produces starts from the natural size rounded to whole
  pixels** (half up, each side at least 1 and at most 2^32 - 1), never from
  the unrounded one: a 1.4x10 viewBox asked for width 1400 renders 1400x14000,
  as a 1x10 drawing would.
- **A size is fitted, never stretched,** and the undriven side is
  `ceil(driven * other / this)` over those rounded sides, in float32 and in
  that order (`_ceil_scaled`). A 30x7 drawing asked for width 100 is 24 tall,
  not 23. So exactly one side is ever passed (`SvgSize`), the one the user
  drove: with both, resvg fits inside the box and the side the user typed
  may not come back.
- **A zoom multiplies the rounded sides and rounds half up**, and a side
  that rounds to 0 is an error rather than a 1-pixel render.
- **The natural size is decided by these rules over the root `<svg>` start
  tag:** a valid `viewBox` makes a percentage `width`/`height` a share of the
  viewBox's side, a missing side follow the viewBox's aspect from the other
  (60 wide on a 30x10 viewBox is 60x20), and neither side mean the viewBox
  itself. Without one, two valid absolute lengths are the size. A length that
  overflows (`1e400`) counts as missing, one not above zero is an invalid
  size. **Anything else is sized by the drawing's content** (its bounding box
  from the origin), which only resvg can compute: `_size_from_content`.
- **A render resvg cannot allocate aborts the whole process**, with no
  exception to catch (a 40000x40000 render under a 3 GB address-space limit).
  So every render this module asks for is bounded before it is asked for,
  which is what shapes `_size_from_content`.
- **Entities are already bounded.** resvg's XML parser refused a 10-level
  billion-laughs as "a possible entity reference loop" in well under a
  millisecond, while old Illustrator exports declaring `<!ENTITY ns_svg ...>`
  in an internal subset render normally, so no DTD refusal is added here. The
  size probe uses expat, which has amplification limits of its own since 2.4,
  and stops at the first start tag.
- **resvg never fetches over the network.** A linked image resolves beside
  the file (`resources_dir`), so an Inkscape drawing linking `texture.png`
  renders it.

**The size cap.** `MAX_SIDE` matches the Resize dialog's largest edge (a test
pins the two equal, since `io/` cannot import the UI constant). A drawing over
it renders with its long side at the cap, so a `width="100000"` file never
asks resvg for a ten-billion-pixel canvas, and a size whose other side would
pass the cap is refused before rendering. The prediction is exact wherever the
natural size is. Where it is not (a content-sized drawing over the cap, sized
only approximately) the long side renders as a square box, which no side can
pass, and every render's PNG header is checked against the cap before its
pixels are decoded all the same.
"""

from __future__ import annotations

import io
import math
import os
import re
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.io.avif_doc import document_from_avif

EXTENSION = ".svg"
FORMAT_NAME = "SVG drawing"

#: Read, never written: an SVG leaves only through another format's save.
WRITABLE = False

CANNOT_WRITE = (
    "daubED opens SVG drawings by rasterising them once and does not write "
    "them. Choose another format."
)

#: `load`'s keyword-only options, each a question the window may ask the user
#: before loading (`MainWindow._load_options_for`).
LOAD_OPTIONS: tuple[str, ...] = ("size",)

#: Embedded base64 images make real SVGs large, so the bound is generous.
MAX_BYTES = 64 * 1024 * 1024

#: The largest side an import renders at. Equal to the Resize dialog's.
MAX_SIDE = 10000

DPI = 96.0

NO_RESVG = (
    "Opening SVG drawings needs the resvg_py package, which is not installed"
)

INVALID_SIZE = "This SVG drawing has an invalid size"

#: Pixels per unit at `DPI`, per the CSS absolute units. `em` and `ex` are
#: resvg's defaults for a root element (a 16px font, ex at half of it).
_UNIT_PX = {
    "": 1.0,
    "px": 1.0,
    "in": DPI,
    "cm": DPI / 2.54,
    "mm": DPI / 25.4,
    "pt": DPI / 72.0,
    "pc": DPI / 6.0,
    "em": 16.0,
    "ex": 8.0,
}

# No surrounding whitespace: resvg treats `width=" 12 "` as no width at all.
_LENGTH = re.compile(
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(px|in|cm|mm|pt|pc|em|ex|%)?"
)
_NUMBER_SEP = re.compile(r"[\s,]+")

_SVG_NAMESPACE = "http://www.w3.org/2000/svg"
#: expat's separator between an element's namespace URI and its local name.
_NS_SEP = " "

#: Above float32's range resvg reports an invalid size.
_F32_MAX = float(np.finfo(np.float32).max)
#: resvg clamps each rounded natural side to this.
_U32_MAX = 2**32 - 1

#: The box the content-sized case renders into first, for its aspect.
_ASPECT_BOX = 1024
#: The long side of the second aspect render a very thin drawing gets.
_THIN_BOX = 65536
#: The most pixels a content-sizing refinement render may produce; its long
#: side is also held to `_THIN_BOX`.
_REFINE_AREA = 2048 * 2048
#: The largest natural long side measured exactly, by one render at it. The
#: margin over the cap covers the refined bracket's error, so a drawing just
#: under the cap is never left an estimate; one in the margin itself is
#: rendered again at the cap by its load, an accepted cost for 16 pixels.
_EXACT_LIMIT = MAX_SIDE + 16


class SvgError(ValueError):
    """An SVG this codec cannot size or render, worded for a user."""


@dataclass(frozen=True)
class SvgSize:
    """The one side an import is rendered at; resvg derives the other from
    the drawing's aspect. Exactly one of the two is set."""

    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        if (self.width is None) == (self.height is None):
            raise ValueError("SvgSize names exactly one side")
        side = self.width if self.width is not None else self.height
        if not 1 <= side <= MAX_SIDE:
            raise ValueError(f"SvgSize side {side} is outside 1..{MAX_SIDE}")


def _round(value: float) -> int:
    """Half up, the way resvg rounds a size, where `round` goes to even."""
    return math.floor(value + 0.5)


def _whole(value: float) -> int:
    """A natural side as resvg rounds it: half up, clamped to 1..2^32 - 1."""
    return min(_U32_MAX, max(1, _round(value)))


def _ceil_scaled(side: int, other: int, this: int) -> int:
    """resvg's undriven side when the side across from `this` is set to
    `side`: `ceil(side * other / this)`, in float32 and in that order."""
    with np.errstate(over="ignore"):
        value = np.float32(np.float32(side) * np.float32(other)) / np.float32(this)
    if not np.isfinite(value):
        return _U32_MAX
    return int(np.ceil(value))


def _read(path: Path) -> bytes:
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_BYTES + 1)
    except OSError as exc:
        raise SvgError(f"Could not read {path.name}: {exc.strerror or exc}") from exc
    if len(data) > MAX_BYTES:
        raise SvgError(
            f"{path.name} is over {MAX_BYTES // (1024 * 1024)} MiB, too large "
            "to open as an SVG drawing"
        )
    return data


class _Stop(Exception):
    """Raised from expat's handler once the root start tag has been seen."""


_DECLARED_ENCODING = re.compile(
    rb"""\s*<\?xml[^>]*?\sencoding\s*=\s*["']([A-Za-z][\w.:-]*)["']"""
)


def _root(data: bytes) -> tuple[dict[str, str], str | None]:
    """The root element's attributes and the declared encoding, if any.

    expat decodes only UTF-8, UTF-16, ASCII and Latin-1 itself, and refuses
    a declared Shift_JIS or GB2312 outright, even over bytes that are really
    UTF-8. So a parse that fails under a declaration is retried once on the
    text `_decode` makes of it, re-encoded as UTF-8."""
    try:
        return _parse_root(data, None)
    except SvgError as first:
        match = _DECLARED_ENCODING.match(data[:512])
        if match is None:
            raise
        declared = match.group(1).decode("ascii")
        try:
            text = _decode(data, declared)
            attrs, _encoding = _parse_root(text.encode("utf-8"), "utf-8")
        except SvgError:
            raise first from None
        return attrs, declared


def _parse_root(data: bytes, encoding: str | None) -> tuple[dict[str, str], str | None]:
    """`_root` for one parse, `encoding` overriding any declaration.

    Namespace-aware, so a root that is `svg` only by its local name (a
    foreign namespace's `svg`) is refused here rather than after a prompt;
    an unprefixed attribute keeps its plain name."""
    from xml.parsers import expat

    parser = expat.ParserCreate(encoding, namespace_separator=_NS_SEP)
    found: dict = {}

    def declaration(_version, encoding, _standalone):
        found["encoding"] = encoding

    def start(name, attrs):
        found["name"] = name
        found["attrs"] = attrs
        raise _Stop

    parser.XmlDeclHandler = declaration
    parser.StartElementHandler = start
    try:
        parser.Parse(data, True)
    except _Stop:
        pass
    except (expat.ExpatError, LookupError, ValueError) as exc:
        raise SvgError(f"This is not a readable SVG drawing ({exc})") from exc
    if "name" not in found:
        raise SvgError("This is not an SVG drawing: it has no root element")
    namespace, _sep, local = found["name"].rpartition(_NS_SEP)
    if local != "svg" or namespace not in ("", _SVG_NAMESPACE):
        shown = local if namespace in ("", _SVG_NAMESPACE) else f"{local} in {namespace}"
        raise SvgError(f"This is not an SVG drawing: its root element is <{shown}>")
    return found["attrs"], found.get("encoding")


def _decode(data: bytes, encoding: str | None) -> str:
    """The text resvg is handed. UTF-16 by its byte-order mark or a declared
    UTF-16/32; otherwise UTF-8 whenever the bytes are valid UTF-8, since a
    mislabelled declaration is the common case and resvg itself reads only
    UTF-8; otherwise the declared encoding."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encoding = "utf-16"
    elif encoding is not None and encoding.lower().replace("_", "-").startswith(
        ("utf-16", "utf-32", "ucs")
    ):
        pass
    else:
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            if encoding is None:
                encoding = "utf-8-sig"
    try:
        return data.decode(encoding)
    except (LookupError, UnicodeDecodeError) as exc:
        raise SvgError(
            f"This SVG drawing's text could not be decoded as {encoding} ({exc})"
        ) from exc


def _length(text: str | None) -> tuple[float, bool] | None:
    """`(value, is_percent)`, absolute values in pixels; None for a missing,
    unparseable or overflowing length, which resvg treats as absent."""
    if text is None:
        return None
    match = _LENGTH.fullmatch(text)
    if match is None:
        return None
    number = float(match.group(1))
    if not math.isfinite(number):
        return None
    unit = match.group(2) or ""
    if unit == "%":
        return number, True
    return number * _UNIT_PX[unit], False


def _viewbox(text: str | None) -> tuple[float, float] | None:
    """The viewBox's width and height, or None when it is absent or invalid
    (resvg ignores a viewBox with a side not above zero, or not finite)."""
    if text is None:
        return None
    parts = [part for part in _NUMBER_SEP.split(text.strip()) if part]
    if len(parts) < 4:
        return None
    try:
        width, height = float(parts[2]), float(parts[3])
    except ValueError:
        return None
    if not (0 < width < math.inf and 0 < height < math.inf):
        return None
    return width, height


def _size_from_attributes(attrs: dict[str, str]) -> tuple[float, float] | None:
    """The unrounded natural size the root's attributes decide, or None when
    the drawing's content decides it instead."""
    box = _viewbox(attrs.get("viewBox"))
    width = _length(attrs.get("width"))
    height = _length(attrs.get("height"))
    if box is None:
        if width is None or height is None or width[1] or height[1]:
            return None
        return width[0], height[0]

    def resolve(length, side):
        value, percent = length
        return side * value / 100.0 if percent else value

    w = None if width is None else resolve(width, box[0])
    h = None if height is None else resolve(height, box[1])
    if w is not None and h is not None:
        return w, h
    if w is not None:
        return w, w * box[1] / box[0]
    if h is not None:
        return h * box[0] / box[1], h
    return box


def _resvg():
    try:
        import resvg_py
    except ImportError as exc:
        raise SvgError(NO_RESVG) from exc
    return resvg_py


def _render(text: str, resources_dir: str, **fit) -> bytes:
    """resvg's PNG of `text`, its `ValueError` turned into an `SvgError`.
    The caller has bounded the size `fit` produces (module docstring)."""
    resvg_py = _resvg()
    try:
        return bytes(
            resvg_py.svg_to_bytes(
                svg_string=text, dpi=DPI, resources_dir=resources_dir, **fit
            )
        )
    except ValueError as exc:
        raise SvgError(f"This SVG drawing could not be rendered: {exc}") from exc


def _png_size(png: bytes) -> tuple[int, int]:
    """Width and height from the PNG's IHDR, without decoding any pixels."""
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


@dataclass(frozen=True)
class _Measured:
    """A natural size and how sure it is (`SvgSizeInfo.precision`), plus the
    render at that size when sizing made one, for `load` to reuse."""

    natural: Size
    precision: str = "exact"
    png: bytes | None = None


def _size_from_content(text: str, resources_dir: str) -> _Measured:
    """The natural size of a drawing whose content decides it, from renders
    each bounded before it is asked for.

    The content's size is what is unknown, so a render at it is never the
    first one tried. A fitted render into `_ASPECT_BOX` bounds the aspect
    below 1024:1; one whose short side is under 2 pixels gets a second at
    `_THIN_BOX`, which bounds it below 65536:1, or else shows the long side
    is at least 65536 and so past the cap (`precision="over"`).

    Zooms then climb by 16x from 2^-20 until neither side rounds to zero.
    The first rung is bounded only by resvg's clamp of each side to 2^32,
    so it renders at most 4096x4096; each later one runs only because the
    rung before it failed, so its short side is under 8 pixels and its long
    side under 8 times the bounded aspect. The rung brackets both sides; a
    refinement render of up to `_REFINE_AREA` pixels narrows them when the
    long side is not already known to be under `_EXACT_LIMIT`. Under that,
    one render at zoom 1 gives the size exactly, and is the render a default
    load would make anyway. Over it, the refined estimate stands
    (`precision="about"`): each side to within half a pixel of the refined
    render, so the estimate is closest on drawings near square.
    """
    box_w, box_h = _png_size(
        _render(text, resources_dir, width=_ASPECT_BOX, height=_ASPECT_BOX)
    )
    wide = box_w >= box_h
    if min(box_w, box_h) < 2:
        fit = {"width": _THIN_BOX} if wide else {"height": _THIN_BOX}
        thin_w, thin_h = _png_size(_render(text, resources_dir, **fit))
        if min(thin_w, thin_h) < 2:
            # At least 65536:1 with the short side at least 1 pixel.
            return _Measured(
                Size(_THIN_BOX, 1) if wide else Size(1, _THIN_BOX), "over"
            )

    error: SvgError | None = None
    for step in range(5, -1, -1):
        zoom = 16.0**-step
        try:
            png = _render(text, resources_dir, zoom=zoom)
        except SvgError as exc:
            error = exc
            continue
        break
    else:
        raise error or SvgError(INVALID_SIZE)
    w, h = _png_size(png)

    if zoom < 1.0 and (max(w, h) + 0.5) / zoom > _EXACT_LIMIT:
        high_long = (max(w, h) + 0.5) / zoom
        high_short = (min(w, h) + 0.5) / zoom
        refine = min(
            1.0,
            math.sqrt(_REFINE_AREA / (high_long * high_short)),
            _THIN_BOX / high_long,
        )
        try:
            # The PNG travels with its zoom: at a refine of 1 it is the
            # natural render itself.
            png = _render(text, resources_dir, zoom=refine)
            w, h = _png_size(png)
            zoom = refine
        except SvgError:
            pass  # a very thin drawing's short side rounds away; keep the rung
    if zoom < 1.0 and (max(w, h) + 0.5) / zoom > _EXACT_LIMIT:
        return _Measured(Size(_whole(w / zoom), _whole(h / zoom)), "about")

    if zoom < 1.0:
        png = _render(text, resources_dir, zoom=1.0)
    natural = Size(*_png_size(png))
    keep = png if max(natural.w, natural.h) <= MAX_SIDE else None
    return _Measured(natural, "exact", keep)


# The measurement of the last content-sized drawing `size_info` sized, so
# the `load` after a size prompt does not repeat its renders. One entry,
# keyed by the file's real path, mtime and size; `load` takes it. Accepted
# blind spots: a linked image edited while the prompt is open, and a rewrite
# to the same byte count inside one mtime tick on a coarse-clock filesystem.
_cache_lock = threading.Lock()
_cached: tuple[tuple, _Measured] | None = None


def _cache_key(path: Path) -> tuple | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (os.path.realpath(path), stat.st_mtime_ns, stat.st_size)


def _take_cached(key: tuple | None) -> _Measured | None:
    global _cached
    with _cache_lock:
        if key is None or _cached is None or _cached[0] != key:
            return None
        measured = _cached[1]
        _cached = None
        return measured


def _store_cached(key: tuple | None, measured: _Measured) -> None:
    global _cached
    with _cache_lock:
        _cached = None if key is None else (key, measured)


def release_cached() -> None:
    """Drop the render `size_info` kept for the next load (a cancelled
    prompt). Never required for correctness; it only frees the memory."""
    global _cached
    with _cache_lock:
        _cached = None


def _measure(
    path: Path, *, cached: _Measured | None = None
) -> tuple[_Measured, str, bool]:
    """`path`'s natural size, the text resvg is given, and whether the
    content decided the size (the expensive case)."""
    data = _read(path)
    attrs, encoding = _root(data)
    text = _decode(data, encoding)
    size = _size_from_attributes(attrs)
    if size is None:
        measured = cached or _size_from_content(text, str(path.parent))
        return measured, text, True
    if not (size[0] > 0 and size[1] > 0) or max(size) > _F32_MAX:
        raise SvgError(INVALID_SIZE)
    return _Measured(Size(_whole(size[0]), _whole(size[1]))), text, False


@dataclass(frozen=True)
class SvgSizeInfo:
    """What a size prompt needs: the drawing's natural size as resvg rounds
    it (`drawn`), and how sure that is. `precision` is "exact", "about" for
    a content-sized drawing over the cap (an estimate, close but not to the
    pixel), or "over" for one too thin to measure (the long side is at least
    `drawn`'s). Every other size derives from `drawn` by resvg's own rule."""

    drawn: Size
    precision: str = "exact"

    def height_for(self, width: int) -> int:
        return _ceil_scaled(width, self.drawn.h, self.drawn.w)

    def width_for(self, height: int) -> int:
        return _ceil_scaled(height, self.drawn.w, self.drawn.h)

    def size_for(self, size: SvgSize) -> Size:
        """What rendering at `size` produces."""
        if size.width is not None:
            return Size(size.width, self.height_for(size.width))
        return Size(self.width_for(size.height), size.height)

    def default(self) -> SvgSize:
        """The long side of `drawn`, at most `MAX_SIDE`: what a load with no
        size renders at."""
        if self.drawn.w >= self.drawn.h:
            return SvgSize(width=min(self.drawn.w, MAX_SIDE))
        return SvgSize(height=min(self.drawn.h, MAX_SIDE))

    @property
    def fitted(self) -> Size:
        """The size a load with no size renders at."""
        return self.size_for(self.default())

    @property
    def max_width(self) -> int:
        """The widest render whose height stays within `MAX_SIDE`; 1 when
        none does."""
        return _largest(lambda width: self.height_for(width) <= MAX_SIDE)

    @property
    def max_height(self) -> int:
        """The tallest render whose width stays within `MAX_SIDE`; 1 when
        none does."""
        return _largest(lambda height: self.width_for(height) <= MAX_SIDE)


def _largest(fits) -> int:
    """The largest side in 1..`MAX_SIDE` that `fits` (monotone), else 1."""
    low, high = 1, MAX_SIDE
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low


def size_info(path: str | os.PathLike) -> SvgSizeInfo:
    """`path`'s natural size and its precision. Raises `SvgError` for
    anything that is not a sizable SVG drawing, an unreadable path included.
    A content-sized drawing's measurement is kept for the next `load`."""
    path = Path(path)
    measured, _text, from_content = _measure(path)
    if from_content:
        _store_cached(_cache_key(path), measured)
    return SvgSizeInfo(measured.natural, measured.precision)


def declared_size(path: str | os.PathLike) -> Size:
    """The size `path` renders at by default: its natural size, fitted under
    `MAX_SIDE` with the aspect kept."""
    return size_info(path).fitted


def load(path: str | os.PathLike, *, size: SvgSize | None = None) -> Document:
    """Rasterise `path` into an editable Document, at `size`'s one side or,
    with none, at `SvgSizeInfo.default` (see the module docstring). For a
    size that is only an estimate, the long side is a square box instead,
    so the side that turns out longest is the one that lands on it."""
    path = Path(path)
    measured, text, _from_content = _measure(
        path, cached=_take_cached(_cache_key(path))
    )
    info = SvgSizeInfo(measured.natural, measured.precision)
    if size is None:
        size = info.default()
    predicted = info.size_for(size)
    # The dialog bounds each box by the other side; a script is not bounded.
    longest = max(predicted.w, predicted.h)
    if longest > MAX_SIDE:
        long_name = "wide" if predicted.w > MAX_SIDE else "tall"
        raise SvgError(
            f"At that size this drawing would be {longest} pixels "
            f"{long_name}, over the {MAX_SIDE} limit"
        )
    if measured.png is not None and predicted == measured.natural:
        png = measured.png  # A fit at the natural size is byte-identical.
    else:
        side = size.width if size.width is not None else size.height
        drives_long = (size.width is not None) == (info.drawn.w >= info.drawn.h)
        if info.precision != "exact" and drives_long:
            # An estimate can have a near-square drawing's orientation
            # wrong; a square box keeps both sides within it either way.
            fit = {"width": side, "height": side}
        elif size.width is not None:
            fit = {"width": side}
        else:
            fit = {"height": side}
        png = _render(text, str(path.parent), **fit)
    width, height = _png_size(png)
    if width > MAX_SIDE or height > MAX_SIDE:
        raise SvgError(
            f"This drawing rendered at {width} x {height}, over the "
            f"{MAX_SIDE} limit"
        )

    from PIL import Image

    # A 10000x10000 render is over Pillow's bomb warning threshold, though
    # under its error one; `MAX_SIDE` already bounds the size, so this
    # silences the warning here only, never the process-wide limit.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(png)) as img:
            rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    # The same single-layer truecolour shape an AVIF opens as.
    return document_from_avif(rgba)
