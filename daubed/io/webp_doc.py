"""Document <-> WebP bridge. An import/export door per `AGENTS.md`'s Testing
section, not the corpus round-trip tier: WebP offers both a lossless and a
lossy save, but only the lossless branch could ever claim the corpus bar, and
this codec does not carry `grAb` or any of the other ancillary state that bar
actually checks.

**Delegates to Pillow**, lazily imported the same way `jpeg_doc` and PNG's
own 16-bit/interlaced fallback already are: WebP's own VP8/VP8L coding is not
something this project has a reason to reimplement.

**Load** always produces a truecolour document, alpha preserved: unlike JPEG,
WebP carries a genuine alpha channel. A still is one layer; an animation is
one layer per frame, bottom first, each carrying its delay, the same "layers
are frames" arrangement `apng_doc` and `gif_doc` use.

**Save defaults to lossless**, unlike JPEG which is unconditionally lossy.
Verified against Pillow 12.3.0, not assumed: a `P`-mode (indexed)
image saved through Pillow's WebP writer comes back `RGB` on reload, no error
or warning, index identity simply gone, so an indexed document goes through
the same `to_rgba` conversion JPEG uses before either a lossless or lossy
save. Separately, `lossless=True` on its own still zeroed a
fully-transparent pixel's colour channels in this same session's check
unless `exact=True` was also passed, at which point the round trip came back
bit-exact. `exact=True` is therefore never a user-facing option: the codec
passes it unconditionally whenever it writes lossless, the same way nothing
asks the user whether PNG should keep its `tRNS` chunk.

**A save is a still or an animation, and `.webp` does not decide which.**
Unlike `.apng` or `.gif`, a WebP is as often a still as an animation, so the
extension cannot answer. `saves_animated` gives the default (a document
carrying animation data saves as one), the save dialog offers it as a
checkbox starting on that default, and `save`/`losses` take the choice as
`animated=`. Called with none, as a script calls them, both use the same
default the checkbox starts on. An animated
save writes one complete frame per visible layer through `webp_riff`, whose
docstring says why Pillow's own animated writer is not used.

**`losses()` is document-dependent**, unlike JPEG's unconditional report. A
truecolour single-layer document saved lossless is bit-exact, so it names
nothing; whether the eventual save is lossy is a save-time choice made in
the dialog after `losses()` has already run, not a document property this
function can see.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np

from daubed.core.color_profile import (
    ColorProfile,
    embeddable_icc,
    profile_from_icc,
    profile_loss,
)
from daubed.core.convert import to_rgba
from daubed.core.document import Document, save_flatten
from daubed.core.flatten import flatten_rgba
from daubed.core.frames import frame_group_losses, frame_sequence, is_animation
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.io import webp_riff
from daubed.io.apng_doc import (
    ALL_HIDDEN_REFUSED,
    DEFAULT_DELAY_MS,
    DISPOSAL_RECOMPUTED_WARNING,
    OPACITY_BLEND_LOST,
    arrived_from_animation,
)
from daubed.io.atomic import write_bytes, writing
from daubed.io.png_doc import still_timing_loss
from daubed.io.refusal import SaveRefusal

EXTENSIONS = (".webp",)
FORMAT_NAME = "WebP image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

DEFAULT_QUALITY = 95

INDEX_LOST = (
    "WebP has no indexed colour, so this image's palette identity will not "
    "be saved"
)
DELAY_CLAMPED = (
    "a frame is shown for longer than WebP's longest delay of "
    f"{webp_riff.MAX_DURATION_MS} ms (about 4.7 hours) and will be saved at "
    "that delay"
)
LOOP_COUNT_CLAMPED = (
    f"this animation's loop count is more than WebP's largest of "
    f"{webp_riff.MAX_LOOP_COUNT} and will be saved as {webp_riff.MAX_LOOP_COUNT}"
)
TOO_LARGE_REFUSED = (
    "this image is {width}x{height}, and a WebP cannot be wider or taller "
    f"than {webp_riff.MAX_SIDE} pixels"
)


class WebpRefusal(webp_riff.WebpError, SaveRefusal):
    """A document a WebP cannot hold, refused before writing."""


def saves_animated(doc: Document) -> bool:
    """Whether a WebP save of `doc` writes an animation when nothing says
    otherwise: exactly when it carries animation data."""
    return is_animation(doc)


def _resolve(doc: Document, animated: bool | None) -> bool:
    return saves_animated(doc) if animated is None else animated


def losses(doc: Document, animated: bool | None = None) -> tuple[str, ...]:
    """What saving `doc` to a WebP would not carry across. Empty for a
    truecolour still, unless it is tagged by `gAMA` or `cHRM` alone: a
    lossless WebP save of one is bit-exact and embeds an ICC profile. Field
    reads only, never a pixel scan or a flatten.

    `animated` is the save's own choice, defaulting to `saves_animated`. An
    animated save adds what a frame cannot carry (opacity and blend mode),
    the source file's own disposal when there was one, and any delay or loop
    count past what the format's fields hold, which the save clamps. A still
    save of one layer carrying animation data names the delay and loop count
    it drops; a stack is left to the window's flatten warning, as for PNG.
    """
    drops = []
    if doc.kind is PixelKind.INDEX8:
        drops.append(INDEX_LOST)
    if not _resolve(doc, animated):
        timing = still_timing_loss(doc)
        if timing is not None:
            drops.append(timing)
    else:
        visible = [doc.layers[i] for i in frame_sequence(doc)]
        if any(
            layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL
            for layer in visible
        ):
            drops.append(OPACITY_BLEND_LOST)
        drops.extend(frame_group_losses(doc))
        if arrived_from_animation(doc):
            drops.append(DISPOSAL_RECOMPUTED_WARNING)
        if any(_frame_delay(layer) > webp_riff.MAX_DURATION_MS for layer in visible):
            drops.append(DELAY_CLAMPED)
        if doc.loop_count is not None and doc.loop_count > webp_riff.MAX_LOOP_COUNT:
            drops.append(LOOP_COUNT_CLAMPED)
    profile = profile_loss(doc.color_profile, holds_icc=True)
    if profile is not None:
        drops.append(profile)
    return tuple(drops)


def document_from_webp(
    rgba: np.ndarray,
    warnings: list[str] | None = None,
    color_profile: ColorProfile | None = None,
) -> Document:
    """Build an editable Document from decoded WebP pixels. Always
    truecolour, single-layer, alpha preserved: WebP has no palette but does
    carry a genuine alpha channel, unlike JPEG."""
    height, width, _ = rgba.shape
    doc = Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=rgba, name="Background")],
        palette=None,
        save_bit_depth=8,
        active_index=0,
        source=None,
        color_profile=color_profile,
        warnings=list(warnings or []),
    )
    doc.validate()
    return doc


def document_from_animated_webp(img, icc: bytes | None = None) -> Document:
    """One RGBA layer per frame of an open animated Pillow image, bottom
    first, each carrying its delay, plus the file's loop count. `icc` is the
    file's own `ICCP` chunk, read from the container by `load`.

    Pillow's WebP decoder hands back every frame already composed to the
    full canvas (blend and disposal applied), so no disposal logic lives
    here. `from_animated_webp` is set only for two or more frames, matching
    GIF and APNG: a one-frame animation has nothing inter-frame to lose, but
    it still loads as an animation through its delay and loop count.
    """
    layers = []
    for i in range(img.n_frames):
        img.seek(i)
        layers.append(
            Layer(
                pixels=np.array(img.convert("RGBA"), dtype=np.uint8),
                name=f"Frame {i + 1}",
                frame=FrameInfo(delay_ms=int(img.info.get("duration", 0))),
            )
        )
    height, width, _ = layers[0].pixels.shape
    color_profile, warnings = profile_from_icc(icc, greyscale=False)
    doc = Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=layers,
        palette=None,
        save_bit_depth=8,
        active_index=0,
        source=None,
        loop_count=int(img.info.get("loop", 0)),
        from_animated_webp=len(layers) > 1,
        color_profile=color_profile,
        warnings=warnings,
    )
    doc.validate()
    return doc


def load(path: str | os.PathLike) -> Document:
    """Read a WebP file into an editable Document: a still as one layer, an
    animation (told apart by the file's own header, see `webp_riff`) as one
    layer per frame."""
    from PIL import Image

    data = Path(path).read_bytes()
    animated = webp_riff.is_animated(data)
    with Image.open(io.BytesIO(data)) as img:
        if animated:
            return document_from_animated_webp(img, webp_riff.icc_profile(data))
        img.load()
        color_profile, warnings = profile_from_icc(
            img.info.get("icc_profile"), greyscale=False
        )
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    return document_from_webp(rgba, warnings, color_profile)


def _frame_delay(layer: Layer) -> int:
    return layer.frame.delay_ms if layer.frame is not None else DEFAULT_DELAY_MS


def _refusal(doc: Document, animated: bool) -> str | None:
    if doc.size.w > webp_riff.MAX_SIDE or doc.size.h > webp_riff.MAX_SIDE:
        return TOO_LARGE_REFUSED.format(width=doc.size.w, height=doc.size.h)
    if animated and not frame_sequence(doc):
        return ALL_HIDDEN_REFUSED
    return None


def refusal(doc: Document) -> str | None:
    """Why `doc` cannot be saved as a WebP at all, or None: a side past what
    the format can hold, or (when it would save as an animation) no visible
    layer to make a frame of. A save the dialog switched to an animation
    raises the second from `save` instead, since this runs before that
    choice is made."""
    return _refusal(doc, saves_animated(doc))


def _animation_bytes(doc: Document, lossless: bool, quality: int) -> bytes:
    """One full-canvas frame per visible layer, bottom first, from the
    layer's own pixels rather than a flatten: a frame is one layer."""
    layers = to_rgba(doc).layers if doc.kind is PixelKind.INDEX8 else doc.layers
    frame_layers = [layers[i] for i in frame_sequence(doc)]
    frames = [
        (
            webp_riff.encode_frame(layer.pixels, lossless, quality),
            min(_frame_delay(layer), webp_riff.MAX_DURATION_MS),
        )
        for layer in frame_layers
    ]
    has_alpha = any(bool((layer.pixels[:, :, 3] != 255).any()) for layer in frame_layers)
    loop = min(doc.loop_count or 0, webp_riff.MAX_LOOP_COUNT)
    return webp_riff.mux(
        doc.size.w, doc.size.h, frames, loop, has_alpha,
        icc=embeddable_icc(doc.color_profile),
    )


def save(
    doc: Document,
    path: str | os.PathLike,
    lossless: bool = True,
    quality: int = DEFAULT_QUALITY,
    animated: bool | None = None,
) -> None:
    """Write a Document to a WebP file, atomically.

    `lossless`, `quality` and `animated` are only ever passed by the save
    dialog; every other caller (a script, a test) gets the defaults the
    dialog itself starts on: lossless, and animated exactly when
    `saves_animated` says so.
    """
    from PIL import Image

    quality = max(1, min(100, quality))
    doc.validate()
    animated = _resolve(doc, animated)
    reason = _refusal(doc, animated)
    if reason is not None:
        raise WebpRefusal(reason)
    if animated:
        write_bytes(Path(path), _animation_bytes(doc, lossless, quality))
        return
    # `save_flatten` answers indices, not colour, for an INDEX8 document, so
    # WebP converts through `to_rgba` first and flattens that instead, the
    # same detour JPEG's save already takes.
    if doc.kind is PixelKind.INDEX8:
        flat = flatten_rgba(to_rgba(doc).layers, doc.size, groups=doc.layer_groups)
    else:
        flat = save_flatten(doc)
    rgba = np.ascontiguousarray(flat)
    img = Image.fromarray(rgba, mode="RGBA")
    icc = embeddable_icc(doc.color_profile)
    profile = {} if icc is None else {"icc_profile": icc}
    with writing(Path(path)) as fh:
        if lossless:
            img.save(fh, format="WEBP", lossless=True, exact=True, **profile)
        else:
            img.save(fh, format="WEBP", quality=quality, **profile)
