"""Which codec handles which extension, as plain data.

There was no dispatch layer before this: every call site imported `png_doc`
directly, which was honest while PNG was the only thing the program could read.
A second format makes that a choice each caller has to get right, and a caller
that guesses wrong writes a PNG into a file named `.daub`.

**Qt-free, so the dispatch itself is testable headless.** The filter strings
live here as plain `(label, extensions)` pairs and the window composes Qt's
`"Label (*.png)"` syntax from them, rather than this module knowing what a Qt
file dialog wants. Keeping the table here is what makes "add a format" one edit
in one place instead of one edit per dialog.

**Flattening is the caller's decision to surface, not this module's to make.**
`save_any` writes what it is asked to write: a multi-layer document saved to
PNG comes out flattened, because that is what PNG is. Warning first is a UI
job, and it belongs where there is a user to warn, but *redirecting* the save
to a different format would be worse than either. Save must never quietly put a
file somewhere other than where it was asked to.
"""

from __future__ import annotations

import os
from pathlib import Path

from daubed.core.document import Document
from daubed.io import (
    apng_doc,
    art_doc,
    avif_doc,
    bmp_doc,
    cur_doc,
    daub_doc,
    dds_doc,
    flat_doc,
    gif_doc,
    ico_doc,
    jpeg_doc,
    miptex_doc,
    ora_doc,
    pcx_doc,
    picture_doc,
    png_doc,
    spr_doc,
    svg_doc,
    tga_doc,
    tiff_doc,
    webp_doc,
)

#: Extension -> the module handling it, for every format the program can
#: *read*. Each codec provides `load(path)`, `FORMAT_NAME` and a `WRITABLE`
#: flag; the ones that write also provide `save(doc, path)`, `losses(doc)` and
#: `refusal(doc)`, so dispatch is a lookup rather than a branch. JPEG is the first codec
#: claiming more than one extension: both point at the same module, and
#: `FORMATS`' own entry lists both under one label.
CODECS = {
    ".png": png_doc,
    bmp_doc.EXTENSION: bmp_doc,
    tga_doc.EXTENSION: tga_doc,
    pcx_doc.EXTENSION: pcx_doc,
    daub_doc.EXTENSION: daub_doc,
    ora_doc.EXTENSION: ora_doc,
    apng_doc.EXTENSION: apng_doc,
    gif_doc.EXTENSION: gif_doc,
    dds_doc.EXTENSION: dds_doc,
    picture_doc.EXTENSION: picture_doc,
    flat_doc.EXTENSION: flat_doc,
    miptex_doc.EXTENSION: miptex_doc,
    spr_doc.EXTENSION: spr_doc,
    art_doc.EXTENSION: art_doc,
    **{ext: jpeg_doc for ext in jpeg_doc.EXTENSIONS},
    **{ext: webp_doc for ext in webp_doc.EXTENSIONS},
    **{ext: avif_doc for ext in avif_doc.EXTENSIONS},
    **{ext: tiff_doc for ext in tiff_doc.EXTENSIONS},
    ico_doc.EXTENSION: ico_doc,
    cur_doc.EXTENSION: cur_doc,
    svg_doc.EXTENSION: svg_doc,
}

#: Extensions that hold an animation rather than a single picture. `.png` is
#: deliberately not here even though a file named `.png` can carry an acTL:
#: this is about what a *save* to this extension means, and saving to `.png`
#: always writes a still (see `png_doc`'s own drop-and-warn on that path).
ANIMATED_EXTENSIONS = frozenset({apng_doc.EXTENSION, gif_doc.EXTENSION})

#: Extensions that keep the layer stack rather than flattening it. Wider than
#: "is the native format" and narrower than "is not a still picture": the
#: native format keeps everything, OpenRaster keeps the stack and nothing else
#: this program's model carries, and the save warning has to tell those two
#: apart from the formats that really do flatten.
LAYERED_EXTENSIONS = frozenset({daub_doc.EXTENSION, ora_doc.EXTENSION})

#: (label, extensions) per format, in the order a file dialog should list them.
#: The native format leads: it is the one that keeps everything a document
#: carries, and `ensure_extension`'s unmatched-filter fallback is `FORMATS[0]`.
#: OpenRaster follows it as the other format that keeps a layer stack.
#:
#: **Labels are derived from each codec's own `FORMAT_NAME`, never written out
#: here.** A hand-written label is a second place a format states its name, and
#: the two drift: the flatten warning said "PNG cannot hold a layer stack" for
#: every format until the name came from one place.
FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (f"{daub_doc.FORMAT_NAME}s", (daub_doc.EXTENSION,)),
    (f"{ora_doc.FORMAT_NAME}s", (ora_doc.EXTENSION,)),
    (f"{png_doc.FORMAT_NAME}s", (".png",)),
    (f"{bmp_doc.FORMAT_NAME}s", (bmp_doc.EXTENSION,)),
    (f"{tga_doc.FORMAT_NAME}s", (tga_doc.EXTENSION,)),
    (f"{tiff_doc.FORMAT_NAME}s", tiff_doc.EXTENSIONS),
    (f"{pcx_doc.FORMAT_NAME}s", (pcx_doc.EXTENSION,)),
    (f"{apng_doc.FORMAT_NAME}s", (apng_doc.EXTENSION,)),
    (f"{gif_doc.FORMAT_NAME}s", (gif_doc.EXTENSION,)),
    (f"{jpeg_doc.FORMAT_NAME}s", jpeg_doc.EXTENSIONS),
    (f"{webp_doc.FORMAT_NAME}s", webp_doc.EXTENSIONS),
    (f"{avif_doc.FORMAT_NAME}s", avif_doc.EXTENSIONS),
    (f"{dds_doc.FORMAT_NAME}s", (dds_doc.EXTENSION,)),
    (f"{svg_doc.FORMAT_NAME}s", (svg_doc.EXTENSION,)),
    (f"{ico_doc.FORMAT_NAME}s", (ico_doc.EXTENSION,)),
    (f"{cur_doc.FORMAT_NAME}s", (cur_doc.EXTENSION,)),
    (f"{picture_doc.FORMAT_NAME}s", (picture_doc.EXTENSION,)),
    (f"{flat_doc.FORMAT_NAME}s", (flat_doc.EXTENSION,)),
    (f"{miptex_doc.FORMAT_NAME}s", (miptex_doc.EXTENSION,)),
    (f"{spr_doc.FORMAT_NAME}s", (spr_doc.EXTENSION,)),
    (f"{art_doc.FORMAT_NAME}s", (art_doc.EXTENSION,)),
)

#: The subset of `FORMATS` a Save As dialog may offer, derived from each
#: codec's own flag rather than written out as a second table nothing keeps in
#: step. The read-only formats (DDS, SVG and the rest) sit after the native one in
#: `FORMATS`, so the native format stays index 0 of both, which is what
#: `ensure_extension`'s unmatched-filter fallback and the Save As dialog's
#: default selection each read.
WRITABLE_FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    row for row in FORMATS if CODECS[row[1][0]].WRITABLE
)


class UnknownFormatError(Exception):
    """A path whose extension no codec claims."""


class ReadOnlyFormatError(UnknownFormatError):
    """A path whose format the program reads but cannot write.

    **Subclasses `UnknownFormatError` deliberately.** Both mean "`save_any`
    cannot write here", and both want the same handling from a caller: let the
    save path report it rather than report it as a cancelled save, which is
    what `main_window`'s existing `except UnknownFormatError` around
    `losses_for` already does.
    """


def extension_of(path: str | os.PathLike) -> str:
    return Path(path).suffix.lower()


def codec_for(path: str | os.PathLike):
    """The module handling `path`'s extension.

    Refuses rather than defaulting to PNG. A silent default is how a document
    ends up saved in a format its name does not claim, and the user finds out
    when something else fails to open it.
    """
    ext = extension_of(path)
    try:
        return CODECS[ext]
    except KeyError:
        known = ", ".join(sorted(CODECS))
        raise UnknownFormatError(
            f"{ext or Path(path).name!r} is not a format daubED handles "
            f"(known: {known})"
        )


def writing_codec_for(path: str | os.PathLike):
    """The module that will *write* `path`, or `ReadOnlyFormatError`.

    Separate from `codec_for` because reading and writing are two different
    questions the moment one format answers them differently. Asked before
    dispatching so a read-only target fails with a sentence a user can act on
    rather than with an `AttributeError` about a missing `save`.
    """
    codec = codec_for(path)
    if not codec.WRITABLE:
        raise ReadOnlyFormatError(codec.CANNOT_WRITE)
    return codec


def load_any(path: str | os.PathLike, **codec_options) -> Document:
    """Read `path` through whichever codec claims its extension.

    `codec_options` reaches the codec's own `load` only when the caller passes
    some (a Doom picture's `transparent_index`, named in its `LOAD_OPTIONS`),
    the same shape as `save_any`: called with none, every codec keeps its
    plain one-argument `load(path)`.
    """
    codec = codec_for(path)
    if codec_options:
        return codec.load(path, **codec_options)
    return codec.load(path)


def save_any(doc: Document, path: str | os.PathLike, **codec_options) -> None:
    """Write `doc` to `path` through whichever codec claims its extension.

    `codec_options` reaches the codec's own `save` only when the caller
    passes some (JPEG's `quality`, from the save dialog's slider); called
    with none, every codec keeps its plain two-argument `save(doc, path)`,
    so this never breaks a codec that accepts no options at all.
    """
    codec = writing_codec_for(path)
    if codec_options:
        codec.save(doc, path, **codec_options)
    else:
        codec.save(doc, path)


def format_name_for(path: str | os.PathLike) -> str:
    """What to call the format `path` names, in a sentence a user reads."""
    return codec_for(path).FORMAT_NAME


def losses_for(
    doc: Document, path: str | os.PathLike, **codec_options
) -> tuple[str, ...]:
    """What saving `doc` to `path` would not carry across. Empty means nothing.

    `codec_options` reaches the codec's own `losses` only when the caller
    passes some (WebP's `animated`, from the save dialog's checkbox), the
    same shape as `save_any`: called with none, every codec not declaring
    `LOSSES_READ_TARGET` keeps its plain one-argument `losses(doc)`.

    **A codec declaring `LOSSES_READ_TARGET` is also passed `target=` the
    destination**, so it can read the header of the file a save would replace
    (bounded, never pixels). A container's other images live only in the file
    on disk once the document has been saved elsewhere, so `losses(doc)` alone
    cannot know that a save back over a multi-size icon or a multi-page TIFF
    destroys them. Every other codec answers from the document, as the
    contract requires.

    **Document-dependent, not a per-format capability flag.** A static table
    would answer "can this format hold alpha" when the question a save dialog
    needs answered is "what does *this* save lose": BMP loses transparency only
    when the document's palette has any, and a warning that fires on every save
    including the majority where nothing is lost is how a warning that matters
    gets trained away.

    Flattening a layer stack is deliberately not in here. That is a property of
    the save rather than of the document, the window already knows it from
    `keeps_layers`, and folding it in would mean every codec restating it.
    """
    codec = writing_codec_for(path)
    if getattr(codec, "LOSSES_READ_TARGET", False):
        codec_options = {**codec_options, "target": Path(path)}
    if codec_options:
        return codec.losses(doc, **codec_options)
    return codec.losses(doc)


def refusal_for(doc: Document, path: str | os.PathLike) -> str | None:
    """The one sentence naming why `doc` cannot be saved to `path` at all, or
    None. Dispatched and failing exactly as `losses_for` does.

    **Separate from `losses_for`, not one more entry in it**, because the two
    want opposite handling: a loss is a question whose answer can be Save,
    while a refusal has no Save to offer, and a window handed one sentence in
    a list of drops cannot tell which it was given.
    """
    return writing_codec_for(path).refusal(doc)


def is_writable(path: str | os.PathLike) -> bool:
    """Whether this program can *write* `path`'s format, as opposed to only
    reading it. False for an extension no codec claims at all.

    Named rather than compared inline for the same reason `is_native` is:
    `save_any`'s guard, `ensure_extension` and the window's Save diversion all
    ask this one question, and a document opened from a read-only format has
    no save target, so Ctrl+S on one must open Save As rather than fail.
    """
    codec = CODECS.get(extension_of(path))
    return codec is not None and codec.WRITABLE


def is_native(path: str | os.PathLike) -> bool:
    """Whether `path` names this program's own format, which keeps everything
    a document carries: provenance, palette, selection and the rest.

    **Not the same question as `keeps_layers`**, which is what a flatten
    warning wants. Saving to OpenRaster keeps the stack while losing plenty
    else, and opening one is opening an imported image rather than reopening a
    document whose author chose how it was stored, which is what the
    open-as-truecolour preference reads this for.
    """
    return extension_of(path) == daub_doc.EXTENSION


def keeps_layers(path: str | os.PathLike) -> bool:
    """Whether saving to `path` keeps the layer stack rather than flattening
    it. True for the native format and for OpenRaster."""
    return extension_of(path) in LAYERED_EXTENSIONS


def is_animated(path: str | os.PathLike) -> bool:
    """Whether `path` names a format that reinterprets the layer stack as a
    sequence of frames, rather than flattening it to one picture."""
    return extension_of(path) in ANIMATED_EXTENSIONS


def filter_string() -> str:
    """The dialog filter: every format separately, plus a combined entry.

    The combined entry goes *first* so opening a directory of mixed files shows
    all of them by default, and "All files" goes last so a file with the wrong
    extension is still reachable.
    """
    every = " ".join(f"*{e}" for _label, exts in FORMATS for e in exts)
    parts = [f"All supported images ({every})"]
    parts += [
        f"{label} ({' '.join(f'*{e}' for e in exts)})" for label, exts in FORMATS
    ]
    parts.append("All files (*)")
    return ";;".join(parts)


def save_filter_string() -> str:
    """The Save As filter. No combined entry and no "All files": saving asks
    which format to write, and a combined entry would not answer that.

    Built from `WRITABLE_FORMATS`, unlike `filter_string` above: offering a
    format the program only reads would produce a path nothing can write, and
    the user would meet that as a failed save rather than as a filter they
    should not have been shown.
    """
    return ";;".join(
        _save_filter_entry(label, exts) for label, exts in WRITABLE_FORMATS
    )


def _save_filter_entry(label: str, exts: tuple[str, ...]) -> str:
    return f"{label} ({' '.join(f'*{e}' for e in exts)})"


def save_filter_for(path: str | os.PathLike | None) -> str:
    """The `save_filter_string` entry Save As should open on for a document
    at `path`: its own format when that is writable, else the native one.

    The native fallback covers an untitled document and one opened from a
    format the program only reads: the native format is the one that keeps
    everything a document carries, so it is the default that loses nothing.
    The entry is built exactly as `save_filter_string` builds it, because Qt
    matches an initial filter against the list by string.
    """
    if path is not None:
        ext = extension_of(path)
        for label, exts in WRITABLE_FORMATS:
            if ext in exts:
                return _save_filter_entry(label, exts)
    return _save_filter_entry(*WRITABLE_FORMATS[0])


def ensure_extension(path: str | os.PathLike, selected_filter: str) -> Path:
    """Apply the dialog's chosen filter to a name typed without an extension.

    Qt returns exactly what was typed, so a user who picks the native format
    and types "sprite" gets a file with no extension, which `codec_for` then
    refuses, turning a successful-looking save into an error message about a
    format. Only ever *adds* an extension: a typed one is the user being
    explicit, and overriding that is the unrequested rewrite this program is
    against.

    **Matched on the extension token, not on the label, and never left
    unmatched.** The filter string comes back from a Qt dialog rather than from
    here, and nothing guarantees it is byte-identical to what was handed in.
    A label comparison that silently stopped matching would return the name
    unextended, and the user would see a save fail with a message about an
    unknown format rather than about anything they did. Falling back to the
    first format keeps the save working even then.

    **A typed extension is honoured only when the program can write it.** A
    typed `.dds` is the one case where leaving the name alone would produce a
    path nothing can save to, so it falls through and becomes
    `texture.dds.png`, exactly the `sprite.v2` to `sprite.v2.daub` behaviour
    this function already has for a suffix it does not recognise.
    """
    path = Path(path)
    if is_writable(path):
        return path
    for _label, exts in WRITABLE_FORMATS:
        if any(f"*{e}" in selected_filter for e in exts):
            # Appended, not substituted: `with_suffix` would turn "sprite.v2"
            # into "sprite.daub" and lose the part the user typed.
            return path.with_name(path.name + exts[0])
    return path.with_name(path.name + WRITABLE_FORMATS[0][1][0])
