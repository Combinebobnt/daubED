"""What a save is about to lose, as the text a user reads before it happens.

Qt-free, so the window's confirmation and the command-line batch entry ask
the same question and get the same sentences. The window shows the text in a
Save/Cancel box; the batch refuses the save and prints it unless told to
accept losses.
"""

from __future__ import annotations

from pathlib import Path

from daubed.core.document import Document
from daubed.core.frames import frame_sequence
from daubed.io import apng_doc, daub_doc, formats, webp_doc

#: Shown when a save is about to lose something the open document has.
#: **Warned about, never redirected**: Save must not quietly put a file
#: somewhere other than where it was asked to, so this offers the save and the
#: cancel, and nothing else.
#:
#: The format is named from `formats.format_name_for`, never written in. This
#: paragraph said "PNG cannot hold a layer stack" for every format the program
#: had, because the name was hardcoded here while `{native}` beside it was not.
#: `{a_format}` carries its own article, from `with_article`.
SAVE_LOSSES_HEADER = "{name} will be saved as {a_format}."

FLATTEN_WARNING = (
    "This document has {count} layers, and {a_format} cannot hold a layer "
    "stack. The layers stay in the open document, but the file will not have "
    "them. Reopening it gives back one flattened layer.\n\n"
    "Save as a {native} instead to keep the stack."
)

#: The third category beside native (keeps the stack) and still (flattens
#: it): an animated format reinterprets the stack as a frame sequence
#: instead of flattening it. Saying "cannot hold a layer stack" here would be
#: false, and the opposite of what actually happens to the layers.
#: `{frames}` counts only visible layers, since those are all the file gets.
#: Every frame here is the raw layer, so blending is always named as lost; an
#: APNG that bakes it in says so instead (`ANIMATION_SINGLE_FRAME_WARNING`).
ANIMATION_BLENDING_CLAUSE = (
    ", and per-layer opacity and blend mode have no meaning as frames"
)
ANIMATION_WARNING = (
    "This document has {layers} layers, and they will be saved as animation "
    "frames, bottom layer first: {frames} in all. Hidden layers are skipped"
    + ANIMATION_BLENDING_CLAUSE
    + "."
)
#: An APNG with one visible layer instead: still one frame with its timing,
#: but its pixels are the still-PNG flatten, blending baked in.
ANIMATION_SINGLE_FRAME_WARNING = (
    "This document has {layers} layers, but only one is visible, so it will "
    "be saved as a single frame, with its opacity and blend mode baked into "
    "the pixels. Hidden layers are skipped."
)

#: Introduces whatever `formats.losses_for` came back with. Rendered as
#: sentences from the codec rather than as a per-format branch here: the window
#: does not know what a format can hold, and should not learn.
LOSSES_INTRO = "Saving to this format will not carry across:"


def with_article(format_name: str) -> str:
    """`format_name` after "a" or "an", chosen by the sound it starts with.
    Every format name with a vowel letter first is also said with a vowel
    sound (an Animated PNG, an AVIF image, an OpenRaster image). So is an
    initialism read letter by letter whose first letter's name starts with
    one (an SVG drawing: "ess"); every other name takes "a" (a BMP image, a
    Doom picture)."""
    first = format_name.split(" ", 1)[0]
    initialism = len(first) > 1 and first.isupper()
    vowel_sound = format_name[:1].upper() in "AEIOU" or (
        initialism and first[0] in _VOWEL_NAMED_LETTERS
    )
    return f"{'an' if vowel_sound else 'a'} {format_name}"


#: Consonants whose spoken names start with a vowel sound: "eff", "aitch",
#: "ell", "em", "en", "ar", "ess", "ex".
_VOWEL_NAMED_LETTERS = "FHLMNRSX"


def save_losses_message(
    document: Document, path: Path, animate: bool | None = None
) -> str | None:
    """The text a save-losses confirmation should show for saving `document`
    to `path`, or `None` if there is nothing to say.

    Pure and Qt-free on purpose, and called by the window's confirmation
    rather than inlined there: an unpatched `QMessageBox` aborts the whole
    pytest process under the `offscreen` platform, so the modal itself stays
    untested, but the branch that decides *what it would say* does not have
    to. The batch entry asks it too, with no modal at all.

    **Three categories, not two.** A layered format keeps the whole stack; an
    ordinary still format (PNG, BMP) flattens it to one picture
    (`FLATTEN_WARNING`); an animated format reinterprets it as a frame
    sequence instead of flattening it at all (`ANIMATION_WARNING`). Testing
    `is_native` alone and assuming "not native" means "flattens" is exactly
    the bug this function exists to not have: it said a GIF/PNG "cannot hold
    a layer stack" for an animated save that was never going to flatten
    anything, and it would say the same of an OpenRaster save, which is why
    the question asked here is `keeps_layers` rather than `is_native`.

    **A `.webp` target is either**, so its extension cannot pick the
    category: `animate` does, defaulting to `webp_doc.saves_animated`, and
    the codec's `losses` is asked the same question. Every other format
    ignores `animate`.

    **An APNG with one visible layer keeps its opacity and blend mode**, so
    its header is `ANIMATION_SINGLE_FRAME_WARNING` rather than the frames
    one: that save takes the still-PNG flatten, which bakes them into the
    pixels, as `apng_doc.losses` also says. A GIF or WebP frame is the raw
    layer, one frame or many.
    """
    path = Path(path)
    body = save_losses_body(document, path, animate)
    if body is None:
        return None
    header = SAVE_LOSSES_HEADER.format(
        name=path.name, a_format=with_article(formats.format_name_for(path))
    )
    return f"{header}\n\n{body}"


def save_losses_body(
    document: Document, path: Path, animate: bool | None = None
) -> str | None:
    """`save_losses_message` without its `SAVE_LOSSES_HEADER` line, or `None`
    when there is nothing to say. The header names the file, so it differs
    for every image; the body does not, which is what lets a batch save
    group images that lose the same things under one prompt."""
    path = Path(path)
    options = {}
    if formats.extension_of(path) in webp_doc.EXTENSIONS:
        animated = webp_doc.saves_animated(document) if animate is None else animate
        options["animated"] = animated
    else:
        animated = formats.is_animated(path)
    flattening = (
        not formats.keeps_layers(path)
        and not animated
        and len(document.layers) >= 2
    )
    reinterpreting = animated and len(document.layers) >= 2
    try:
        drops = formats.losses_for(document, path, **options)
    except formats.UnknownFormatError:
        # The save itself is about to fail on this and report it properly.
        # Refusing here instead would report it as a cancelled save.
        return None
    if not flattening and not reinterpreting and not drops:
        return None

    a_format = with_article(formats.format_name_for(path))
    parts = []
    if flattening:
        parts.append(
            FLATTEN_WARNING.format(
                count=len(document.layers), a_format=a_format, native=daub_doc.FORMAT_NAME
            )
        )
    elif reinterpreting:
        frames = len(frame_sequence(document))
        # One visible layer in an APNG is one frame flattened as a still,
        # baking its opacity and blend mode in.
        if formats.extension_of(path) == apng_doc.EXTENSION and apng_doc.bakes_blending(document):
            parts.append(ANIMATION_SINGLE_FRAME_WARNING.format(layers=len(document.layers)))
        else:
            parts.append(
                ANIMATION_WARNING.format(
                    layers=len(document.layers),
                    frames=f"{frames} frame" if frames == 1 else f"{frames} frames",
                )
            )
    if drops:
        listed = "\n".join(f"  • {sentence}" for sentence in drops)
        parts.append(f"{LOSSES_INTRO}\n{listed}")
    return "\n\n".join(parts)



#: How many file names a batch loss prompt lists per group before "and N more".
BATCH_NAMES_SHOWN = 6


def batch_names(names: list[str]) -> str:
    """`names` capped at `BATCH_NAMES_SHOWN`, the rest counted."""
    shown = ", ".join(names[:BATCH_NAMES_SHOWN])
    if len(names) > BATCH_NAMES_SHOWN:
        shown += f" and {len(names) - BATCH_NAMES_SHOWN} more"
    return shown


def batch_losses_message(sections: list[tuple[str, list[tuple[str, list[str]]]]]) -> str:
    """One prompt's text for a batch save, Qt-free like `save_losses_message`.

    `sections` is one `(format_name, groups)` pair per format, each group a
    `(body, file names)` pair: images that lose the same things share a body
    and so appear once, under one capped list of names. Each section opens
    with its own header naming the format once, in place of the per-file
    `SAVE_LOSSES_HEADER`.
    """
    parts = []
    for format_name, groups in sections:
        total = sum(len(names) for _, names in groups)
        images = "image" if total == 1 else "images"
        each = "" if total == 1 else " each"
        parts.append(f"{total} {images} will{each} be saved as {with_article(format_name)}.")
        for body, names in groups:
            parts.append(f"{batch_names(names)}:\n\n{body}")
    return "\n\n".join(parts)

__all__ = [
    "ANIMATION_BLENDING_CLAUSE",
    "ANIMATION_SINGLE_FRAME_WARNING",
    "ANIMATION_WARNING",
    "BATCH_NAMES_SHOWN",
    "FLATTEN_WARNING",
    "LOSSES_INTRO",
    "SAVE_LOSSES_HEADER",
    "batch_losses_message",
    "batch_names",
    "save_losses_body",
    "save_losses_message",
    "with_article",
]
