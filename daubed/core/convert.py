"""Converting a document between indexed and truecolour.

Both directions build the complete replacement layer list first and hand it
back together with the document scalars that must change with it. Nothing here
mutates the document: `validate()` requires every layer's kind to match the
document's, and an indexed document to carry a palette, so a document caught
half-way through a conversion is *invalid* rather than merely odd, and an
undo that walked back through that state would be too. The caller swaps
everything in one step.

**Indexed to truecolour is always allowed and always lossless.** The palette's
straight-RGBA LUT is padded to 256 entries, so even an index past the end of a
short `PLTE` resolves to transparent rather than raising, and per-index alpha
carries across exactly: the LUT is built from the file's `tRNS` rather than
from the single derived `transparent_index`, so a file with two transparent
indices keeps both.

**Truecolour to indexed is exact-match by default, and then refuses rather
than guessing.** A pixel whose colour is not an exact entry in the palette
makes the whole conversion fail with a count. That is this program's founding
rule applied literally: real Doom palettes hold byte-identical duplicate
entries (doom.wad's has 249 unique colours in 256), and the transparent index
(usually 247, which repeats the black at index 0) can duplicate an opaque colour, so
nearest-colour matching can silently turn transparent pixels opaque,
punching holes in a texture by colour proximity alone.

**Nearest colour (`MatchStrategy.CLOSEST`) is opt-in, and carries
transparency structurally, never by proximity.** A fully transparent pixel
goes to the transparent entry; a palette with none gains one (appended under
256 entries, or the caller's `hole_index` made alpha 0 in a full one, its RGB
kept), the same rule Load Palette's Remap follows for its carriers. A pixel
with an exact entry keeps it and is never dithered. Only a fully opaque pixel
with no exact entry moves, and only onto a fully opaque entry, so nothing
turns translucent or vanishes by being near a hole. A partly transparent pixel
with no exact entry refuses: which way its alpha should go is the user's call,
and Alpha Threshold is the step that makes it. The exact lookup runs against
the *result* palette, after the hole is made, so an opaque pixel equal to the
hole's old colour cannot match it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from daubed.core import palette_ops
from daubed.core.document import Document, depth_for
from daubed.core.error_diffusion import KERNELS, diffuse, step_count
from daubed.core.history.structural import DocumentScalars
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import LUT_SIZE, Palette
from daubed.core.palette_remap import CELL, METHODS, dither_offsets
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.selection import Selection


class MatchStrategy(Enum):
    """How a truecolour pixel is turned into a palette index."""

    #: Only a colour that is already in the palette converts. Anything else
    #: fails the whole conversion.
    EXACT = "exact"

    #: An exact entry where there is one, else the nearest fully opaque
    #: entry. Opt-in: see the module docstring.
    CLOSEST = "closest"


def _shown(colors) -> str:
    return ", ".join("#{:02X}{:02X}{:02X} alpha {}".format(*c) for c in colors[:4])


class ConversionRefused(Exception):
    """Raised when a conversion would have to guess.

    Carries the numbers a message can be built from rather than a formatted
    string, so the UI decides how to say it. `message` replaces the default
    sentence for a refusal that is about something other than a missing entry.
    """

    def __init__(
        self,
        pixel_count: int,
        colors: tuple[tuple[int, ...], ...],
        message: str | None = None,
    ) -> None:
        self.pixel_count = pixel_count
        self.colors = colors
        super().__init__(
            message
            if message is not None
            else f"{pixel_count} pixel(s) have no exact entry in the palette "
            f"({len(colors)} distinct colour(s), e.g. {_shown(colors)}). Converting "
            "would have to guess which index each one means."
        )


class SoftAlphaRefused(ConversionRefused):
    """Nearest colour met partly transparent pixels with no exact entry.

    Its own class so a caller can tell it from the refusals Nearest colour
    answers: this one only Alpha Threshold does.
    """

    def __init__(self, pixel_count: int, colors: tuple[tuple[int, ...], ...]) -> None:
        super().__init__(
            pixel_count,
            colors,
            f"{pixel_count} partly transparent pixel(s) have no exact entry in "
            f"the palette ({len(colors)} distinct colour(s), e.g. {_shown(colors)}). "
            "Nearest colour moves only fully opaque pixels. Run Adjustments > "
            "Alpha > Alpha Threshold first to make every pixel fully opaque or "
            "fully transparent.",
        )


class LayerBlendRefused(ConversionRefused):
    """A layer has its own opacity or blend mode, which an indexed document
    cannot hold.

    Refused rather than baked: blending is not associative, so baking one
    layer into the pixels changes the picture whenever it sits over others,
    and baking the whole stack is Flatten Image. Its own class because it is
    about no pixel at all, so a caller's pixel-shaped advice reads wrong for
    it. `layer_name` is the topmost such layer, `others` how many more.
    """

    def __init__(self, layer_name: str, others: int) -> None:
        self.layer_name = layer_name
        self.others = others
        if others:
            noun = "layer" if others == 1 else "layers"
            subject = f'Layer "{layer_name}" and {others} other {noun} have their'
        else:
            subject = f'Layer "{layer_name}" has its'
        super().__init__(
            0,
            (),
            f"{subject} own opacity or blend mode, which an indexed image "
            "cannot keep.",
        )


class GroupBlendRefused(ConversionRefused):
    """A group needs Pass Through at full opacity to survive indexing."""

    def __init__(self, group_name: str) -> None:
        self.group_name = group_name
        super().__init__(
            0, (), f'Layer group "{group_name}" has its own opacity or blend mode, '
            "which an indexed image cannot keep.",
        )


def nonplain_refusal(document: Document) -> LayerBlendRefused | GroupBlendRefused | None:
    """Refuse any nonplain layer or group, hidden ones included.

    An indexed document validates every descriptor. Reads no pixels, so it
    is cheap to ask often.
    """
    for group in getattr(document, "layer_groups", ()):
        if group.opacity != 1.0 or group.blend_mode is not None:
            return GroupBlendRefused(group.name)
    offenders = [
        layer
        for layer in reversed(document.layers)
        if layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL
    ]
    if not offenders:
        return None
    return LayerBlendRefused(offenders[0].name, len(offenders) - 1)


@dataclass(frozen=True)
class Conversion:
    """A prepared conversion: the replacement layers and the scalars.

    Returned rather than applied, and returned as pieces rather than as a new
    `Document`, because the document being converted has to survive: its undo
    stack, its clean pointer and every history item resolving a layer by uid
    all live on the object the user is editing.
    """

    layers: list[Layer]
    scalars: DocumentScalars
    warnings: tuple[str, ...] = ()


def to_rgba(document: Document) -> Conversion:
    """Expand an indexed document into straight RGBA. Always exact."""
    if document.kind is not PixelKind.INDEX8:
        raise ValueError("this document is already truecolour")
    if document.palette is None:
        raise ValueError("an indexed document must have a palette to convert")

    lut = document.palette.lut_straight
    layers = [
        layer.replacement(lut[layer.pixels], keep_uid=False) for layer in document.layers
    ]
    return Conversion(
        layers=layers,
        scalars=dataclasses.replace(
            DocumentScalars.of(document),
            kind=PixelKind.RGBA8,
            palette=None,
            save_bit_depth=8,
        ),
    )


def to_indexed(
    document: Document,
    palette: Palette | None = None,
    *,
    strategy: MatchStrategy = MatchStrategy.EXACT,
    save_bit_depth: int | None = None,
    method: str = "none",
    dither: int = 0,
    hole_index: int | None = None,
    progress: Progress = NULL_PROGRESS,
) -> Conversion:
    """Reduce a truecolour document to indices in `palette`.

    With no palette, the one the document carried before it was converted to
    truecolour is used, so converting out and back needs no argument and no
    dialog. A truecolour document that never had one needs a palette supplied:
    `palette_from_colours` builds one from the image's own colours, or the
    caller passes one the user chose. Matching is exact unless `strategy` is
    `CLOSEST`, which the user turns on knowing what it does.

    **Fully transparent pixels need a transparent entry.** A palette with
    none (a PLAYPAL never has one) gains `(0, 0, 0, 0)` at the end when it
    holds fewer than 256 entries, so erased pixels do not refuse the whole
    conversion; the converted document carries that longer palette. A full
    palette with no transparent entry still refuses with the count, except
    under `CLOSEST` with a `hole_index`, which that index becomes.

    `method`, `dither`, `hole_index` and `progress` belong to `CLOSEST`
    (`_to_indexed_closest`) and raise `ValueError` under `EXACT`. A layer or
    group with its own opacity or blend mode refuses under either strategy,
    before any palette is looked at.
    """
    if document.kind is not PixelKind.RGBA8:
        raise ValueError("this document is already indexed")
    if strategy is MatchStrategy.EXACT and (
        method != "none" or dither or hole_index is not None or progress is not NULL_PROGRESS
    ):
        raise ValueError(
            "dither, a hole index and progress belong to nearest-colour "
            "conversion; exact matching takes none of them"
        )
    refused = nonplain_refusal(document)
    if refused is not None:
        raise refused

    palette = palette if palette is not None else document.former_palette
    if palette is None:
        raise ValueError(
            "no palette to convert into: this document did not come from an "
            "indexed one, so an index for each colour would have to be "
            "invented rather than looked up"
        )
    if save_bit_depth is None:
        save_bit_depth = (
            document.former_save_bit_depth
            if document.former_save_bit_depth is not None
            else 8
        )
    if strategy is MatchStrategy.CLOSEST:
        return _to_indexed_closest(
            document, palette, save_bit_depth=save_bit_depth, method=method,
            dither=dither, hole_index=hole_index, progress=progress,
        )
    if strategy is not MatchStrategy.EXACT:
        raise ValueError(f"unknown match strategy {strategy!r}")

    # The remembered indices describe the palette this document left, so they
    # mean nothing against a different one the caller supplied. Identity, not
    # equality, matching the memo's own test below.
    hints: dict[int, np.ndarray] = {}
    if palette is document.former_palette and document.former_indices:
        hints = document.former_indices

    requested = palette
    layers, tally, every_layer_hinted = _map_layers(document, palette, hints)
    if _wants_a_transparent_entry(palette, tally):
        palette = with_transparent_entry(palette)
        save_bit_depth = max(save_bit_depth, depth_for(len(palette) - 1, len(palette)))
        layers, tally, every_layer_hinted = _map_layers(document, palette, hints)

    if tally.missing_colors:
        raise ConversionRefused(
            tally.missing_pixels, tuple(tally.missing_colors.values())
        )

    # **The memo, not a fresh question**, and only where the remembered
    # indices did not already answer it. Asking here would mean asking from
    # colour, which cannot tell a pixel that really moves index from one that
    # was already on the lowest of its duplicates. `convert_to_rgba` worked
    # the true answer out while the indices were still there. Identity, not
    # equality, because `Palette` is `eq=False` and, more to the point, a
    # *different* palette the caller supplied is one this document was never
    # measured against, so the memo does not describe it and nothing is said.
    #
    # **"Every layer had a hint", not "every pixel resolved".** A pixel edited
    # after the conversion has no index identity left to lose, which is this
    # module's own stated position at `indices_for_rgba`, so re-warning about
    # it would be exactly the false alarm the memo exists to avoid.
    warnings = ()
    if (
        not every_layer_hinted
        and requested is document.former_palette
        and document.former_renumbering_warning
    ):
        warnings = (document.former_renumbering_warning,)

    return Conversion(
        layers=layers,
        scalars=dataclasses.replace(
            DocumentScalars.of(document),
            kind=PixelKind.INDEX8,
            palette=palette,
            save_bit_depth=save_bit_depth,
            selection=_half_shape(document.selection),
        ),
        warnings=warnings,
    )


def _map_layers(
    document: Document, palette: Palette, hints: dict[int, np.ndarray]
) -> tuple[list[Layer], _MatchTally, bool]:
    """Every layer of `document` matched into `palette`: the replacement
    layers, what could not be placed, and whether every layer had a hint."""
    lookup, _ambiguous = _exact_lookup(palette)
    tally = _MatchTally()
    layers = []
    every_layer_hinted = True
    for layer in document.layers:
        hint = hints.get(layer.uid)
        if hint is None or hint.shape != layer.pixels.shape[:2]:
            hint = None
            every_layer_hinted = False
        pixels = _clear_to_transparent(layer.pixels, lookup, palette, hint)
        layers.append(
            layer.replacement(
                _map_to_indices(pixels, lookup, tally, hint=hint, palette=palette),
                keep_uid=False,
            )
        )
    return layers, tally, every_layer_hinted


def _wants_a_transparent_entry(palette: Palette, tally: _MatchTally) -> bool:
    """Whether invisible pixels failed to match a palette with no
    transparent entry, and the palette has room for one.

    Decided from what failed to match rather than from whether any alpha-0
    pixel exists: an index past the end of a short `PLTE` reads back as
    `(0, 0, 0, 0)` and its remembered index resolves it, so that round trip
    must keep its palette unchanged. Added even when visible colours also
    miss, so the refusal then counts only the pixels a user can see.
    """
    return (
        palette.transparent_index is None
        and len(palette) < LUT_SIZE
        and any(colour[3] == 0 for colour in tally.missing_colors.values())
    )


def with_transparent_entry(palette: Palette) -> Palette:
    """`palette` with `(0, 0, 0, 0)` appended, and its alpha table extended
    to cover it so the entry stays transparent on save. Every existing index
    keeps its number, so remembered indices still mean what they did."""
    entries = np.concatenate([palette.entries, np.zeros((1, 4), np.uint8)])
    return Palette(entries=entries, trns_length=len(entries))


# ----------------------------------------------------------------------
# Nearest colour
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ClosestPlan:
    """What a nearest-colour conversion will do, found without searching.

    `palette` is the one the image will carry: the chosen palette, with a
    transparent entry appended at `appended_at` or the entry at `hole_index`
    made alpha 0 when the image has clear pixels and the palette nowhere to
    put them. `changed_pixels` / `changed_colours` count the fully opaque
    pixels with no exact entry, which are the ones that move.
    """

    palette: Palette
    changed_pixels: int
    changed_colours: int
    appended_at: int | None = None
    hole_index: int | None = None


def _translucent_entries(palette: Palette) -> frozenset[int]:
    """Partly transparent entries, which an opaque pixel must not reach by
    proximity: it would turn translucent. Alpha-0 entries drop out of every
    nearest search on their own (`Palette.eligible_indices`)."""
    alphas = palette.entries[:, 3]
    return frozenset(int(i) for i in np.flatnonzero((alphas != 0) & (alphas != 255)))


def _rgba_rows(keys: np.ndarray) -> np.ndarray:
    """Packed `_as_uint32` keys back to `(N, 4)` RGBA, vectorised."""
    return np.ascontiguousarray(keys, dtype=np.uint32).view(np.uint8).reshape(-1, 4)


def _closest_result_palette(
    document: Document, palette: Palette, hole_index: int | None
) -> tuple[Palette, int | None, int | None]:
    """The palette a nearest-colour conversion leaves, with where its
    transparent entry came from: `(palette, appended_at, hole_index)`."""
    if palette.transparent_index is not None:
        return palette, None, None
    clear = [layer.pixels[:, :, 3] == 0 for layer in document.layers]
    clear_count = sum(int(np.count_nonzero(mask)) for mask in clear)
    if not clear_count:
        return palette, None, None
    if len(palette) < LUT_SIZE:
        return with_transparent_entry(palette), len(palette), None
    if hole_index is not None and 0 <= hole_index < len(palette):
        rgb = palette.entries[hole_index, :3]
        return palette.with_entries({hole_index: (*rgb, 0)}), None, hole_index
    keys = np.unique(
        np.concatenate(
            [_as_uint32(layer.pixels)[mask] for layer, mask in zip(document.layers, clear)]
        )
    )
    colors = tuple(tuple(int(v) for v in row) for row in _rgba_rows(keys))
    named = (
        "no index was named to become one"
        if hole_index is None
        else f"index {hole_index} is past its end"
    )
    raise ConversionRefused(
        clear_count,
        colors,
        f"{clear_count} fully transparent pixel(s) need a transparent entry, but "
        f"the palette is full ({len(palette)} colours) with none, and {named}.",
    )


def closest_precheck(
    document: Document, palette: Palette | None = None, hole_index: int | None = None
) -> ClosestPlan:
    """Everything a nearest-colour conversion can refuse, and what it will
    change, **without running the nearest search**.

    The exact lookup's misses against the result palette, split by alpha: a
    fully transparent miss goes to the transparent entry, a partly transparent
    one refuses (`SoftAlphaRefused`), a fully opaque one is counted as moving.
    So it costs what an exact dry run costs, and a caller can run it before
    committing a live tool and convert for real once afterwards.

    Raises `ConversionRefused` when clear pixels meet a full palette with no
    transparent entry and no usable `hole_index`, when opaque pixels must
    move but every entry is transparent or partly so, and when a layer or
    group has its own opacity or blend mode.
    """
    if document.kind is not PixelKind.RGBA8:
        raise ValueError("this document is already indexed")
    refused = nonplain_refusal(document)
    if refused is not None:
        raise refused
    palette = palette if palette is not None else document.former_palette
    if palette is None:
        raise ValueError("no palette to convert into")
    result, appended_at, made_hole = _closest_result_palette(document, palette, hole_index)
    lookup, _ambiguous = _exact_lookup(result)
    known = np.fromiter(lookup, dtype=np.uint32, count=len(lookup))

    soft_pixels = 0
    soft_keys = []
    opaque_pixels = 0
    opaque_keys = []
    for layer in document.layers:
        unique, counts = np.unique(_as_uint32(layer.pixels).ravel(), return_counts=True)
        missing = ~np.isin(unique, known)
        unique, counts = unique[missing], counts[missing]
        alpha = _rgba_rows(unique)[:, 3]
        soft = (alpha != 0) & (alpha != 255)
        soft_pixels += int(counts[soft].sum())
        soft_keys.append(unique[soft])
        opaque = alpha == 255
        opaque_pixels += int(counts[opaque].sum())
        opaque_keys.append(unique[opaque])

    if soft_pixels:
        keys = np.unique(np.concatenate(soft_keys))
        raise SoftAlphaRefused(
            soft_pixels, tuple(tuple(int(v) for v in row) for row in _rgba_rows(keys))
        )
    opaque_unique = (
        np.unique(np.concatenate(opaque_keys)) if opaque_keys else np.zeros(0, np.uint32)
    )
    if opaque_pixels:
        try:
            result.eligible_indices(exclude=_translucent_entries(result))
        except ValueError:
            raise ConversionRefused(
                opaque_pixels,
                tuple(tuple(int(v) for v in row) for row in _rgba_rows(opaque_unique[:16])),
                "Every colour in the palette is transparent or partly transparent, "
                f"so {opaque_pixels} opaque pixel(s) have nowhere to go.",
            ) from None
    return ClosestPlan(
        palette=result,
        changed_pixels=opaque_pixels,
        changed_colours=int(opaque_unique.size),
        appended_at=appended_at,
        hole_index=made_hole,
    )


def _to_indexed_closest(
    document: Document,
    palette: Palette,
    *,
    save_bit_depth: int,
    method: str,
    dither: int,
    hole_index: int | None,
    progress: Progress,
) -> Conversion:
    """`to_indexed` under `MatchStrategy.CLOSEST`. Every layer, hidden ones
    included, in this order per pixel: alpha 0 to the transparent entry, an
    exact entry kept, and a fully opaque miss to the nearest fully opaque
    entry (`closest_precheck` has refused anything else).

    Dither is Load Palette's Remap's, so the two cannot disagree: `"ordered"`
    shifts each moving pixel by its document-anchored Bayer cell's offset
    before the search, and the error diffusion methods treat transparent and
    exact pixels as barriers, so no error crosses a hole or moves an exact
    colour. Remembered indices (`former_indices`) answer an exact question,
    so this ignores them.
    """
    if method not in METHODS:
        raise ValueError(f"unknown dither method {method!r}")
    if not 0 <= dither <= 100:
        raise ValueError(f"dither must be 0..100, got {dither}")
    plan = closest_precheck(document, palette, hole_index)
    result = plan.palette
    lookup, _ambiguous = _exact_lookup(result)
    exclude = _translucent_entries(result)
    eligible = result.eligible_indices(exclude=exclude) if plan.changed_pixels else None

    kernel = KERNELS.get(method) if dither else None
    steps = step_count(document.size.h, document.size.w, kernel) if kernel else 0
    total = steps * len(document.layers)
    offsets = None
    if method == "ordered" and dither:
        offsets = np.rint(dither_offsets(palette, dither)).astype(np.int32)

    layers = []
    largest = 0
    for number, layer in enumerate(document.layers):
        pixels = _clear_to_transparent(layer.pixels, lookup, result, None)
        indices, unmatched = _map_to_indices(pixels, lookup, None, with_unmatched=True)
        if kernel is not None:
            if unmatched.any():
                # Alpha-0 pixels are matched by now, to the transparent entry,
                # so they are barriers along with every exact pixel.
                fixed = ~unmatched
                positions = diffuse(
                    pixels[:, :, :3], fixed, result.entries[eligible, :3], kernel, dither,
                    progress=progress, progress_offset=number * steps, progress_total=total,
                )
                moving = ~fixed
                indices[moving] = eligible[positions[moving]]
                del positions
            elif steps:
                progress.report((number + 1) * steps, total)
        elif unmatched.any():
            rgb = pixels[unmatched][:, :3].astype(np.int32)
            if offsets is not None:
                ys, xs = np.nonzero(unmatched)
                rgb = np.clip(rgb + offsets[ys % CELL, xs % CELL][:, None], 0, 255)
            indices[unmatched] = result.nearest_indices(rgb, exclude=exclude)
        if indices.size:
            largest = max(largest, int(indices.max()))
        layers.append(layer.replacement(indices, keep_uid=False))

    return Conversion(
        layers=layers,
        scalars=dataclasses.replace(
            DocumentScalars.of(document),
            kind=PixelKind.INDEX8,
            palette=result,
            save_bit_depth=max(save_bit_depth, depth_for(largest, len(result))),
            selection=_half_shape(document.selection),
        ),
    )


class PaletteTooLarge(Exception):
    """Raised when an image has more distinct colours than a palette holds.

    Carries the count, for the same reason `ConversionRefused` carries its
    numbers: the UI says it however it needs to.
    """

    def __init__(self, count: int) -> None:
        self.count = count
        super().__init__(
            f"This image uses {count:,} distinct colours, more than the "
            f"{LUT_SIZE} a palette can hold."
        )


def palette_from_colours(document: Document) -> Palette:
    """A palette holding exactly the colours `document` uses, so converting
    onto it is lossless by construction.

    Every layer counts, hidden ones included, since the conversion converts
    them all. **Every alpha-0 pixel collapses to one transparent entry**,
    `(0, 0, 0, 0)` at index 0, because an invisible pixel's RGB is leftover
    rather than a colour choice (`to_indexed` maps them there the same way).
    The rest follow in ascending RGBA order, which is deterministic on any
    machine. Raises `PaletteTooLarge` past 256 entries.

    `trns_length` covers the last entry that is not fully opaque, so a
    partial-alpha colour keeps its alpha on save as well as the transparent
    one: the PNG writer takes alpha only from the first `trns_length` entries.
    """
    if document.kind is not PixelKind.RGBA8:
        raise ValueError("this document is already indexed")
    keys = []
    any_clear = False
    for layer in document.layers:
        flat = layer.pixels.reshape(-1, 4)
        clear = flat[:, 3] == 0
        any_clear = any_clear or bool(clear.any())
        seen = flat[~clear].astype(np.uint32)
        # Packed arithmetically rather than by a view, so the order is the
        # same whatever the machine's byte order.
        packed = (seen[:, 0] << 24) | (seen[:, 1] << 16) | (seen[:, 2] << 8) | seen[:, 3]
        keys.append(np.unique(packed))
    unique = np.unique(np.concatenate(keys))
    count = int(unique.size) + (1 if any_clear else 0)
    if count > LUT_SIZE:
        raise PaletteTooLarge(count)
    rows = np.stack(
        [(unique >> shift) & 0xFF for shift in (24, 16, 8, 0)], axis=1
    ).astype(np.uint8)
    if any_clear:
        rows = np.concatenate([np.zeros((1, 4), np.uint8), rows])
    non_opaque = np.flatnonzero(rows[:, 3] != 255)
    trns_length = int(non_opaque[-1]) + 1 if non_opaque.size else None
    return Palette(entries=rows, trns_length=trns_length)


def _half_shape(selection: Selection | None) -> Selection | None:
    """A feathered selection as its `coverage >= 128` shape, the one its ants
    trace, since an indexed pixel cannot take a fraction of an edit.

    **Nothing at 50% deselects** rather than keeping an empty selection,
    the same answer a selection tool gives when its region comes out empty.
    """
    if selection is None or selection.coverage is None:
        return selection
    half = Selection.from_mask(
        selection.bounds, selection.filled_window(selection.bounds)
    )
    return None if half.is_empty else half


def _clear_to_transparent(
    pixels: np.ndarray,
    lookup: dict[int, int],
    palette: Palette,
    hint: np.ndarray | None,
) -> np.ndarray:
    """`pixels` with every alpha-0 pixel no entry matches exactly recoloured
    to the palette's lowest transparent entry, for `to_indexed` and (through
    `clear_invisible_to_transparent`) a paste.

    **An invisible pixel's RGB is leftover, not a colour choice.** The Eraser
    and Alpha Threshold both keep RGB under alpha 0, so a truecolour edit
    leaves `(r, g, b, 0)` colours no palette holds, and exact matching would
    refuse a conversion over pixels nobody can see. Mapping them to the
    transparent entry chooses nothing visible.

    **`indices_for_rgba` itself stays exact**: a paste clears its block with
    this first and then asks it, so the matching rule has one home. An alpha-0
    pixel that does match an entry exactly (a second transparent index) keeps
    it, and a palette with no transparent entry changes nothing, so the
    conversion still refuses with its count. Returns `pixels` itself when
    there is nothing to change.

    **A pixel the hint resolves is left alone.** An index past the end of a
    short `PLTE` comes out as `(0, 0, 0, 0)`, which may match no entry, and
    `_map_to_indices` restores it from the hint; recolouring it first would
    land it on the transparent entry instead.
    """
    transparent = palette.transparent_index
    if transparent is None:
        return pixels
    clear = pixels[:, :, 3] == 0
    if not clear.any():
        return pixels
    known = np.fromiter(lookup, dtype=np.uint32, count=len(lookup))
    positions = np.flatnonzero(clear)
    unmatched = positions[~np.isin(_as_uint32(pixels).ravel()[positions], known)]
    if hint is not None and hint.shape == pixels.shape[:2] and unmatched.size:
        remembered = palette.lut_straight[hint.ravel()[unmatched]]
        found = np.all(remembered == pixels.reshape(-1, 4)[unmatched], axis=1)
        unmatched = unmatched[~found]
    if not unmatched.size:
        return pixels
    # C order, so the reshape below is a view and the write lands in `out`.
    out = np.array(pixels, copy=True, order="C")
    out.reshape(-1, 4)[unmatched] = palette.entries[transparent]
    return out


def clear_invisible_to_transparent(pixels: np.ndarray, palette: Palette) -> np.ndarray:
    """`_clear_to_transparent` for one loose (h, w, 4) array with no hint,
    what a paste into an indexed document runs before `indices_for_rgba`.

    An erased truecolour block carries the same invisible leftovers a
    conversion does, so the two map them the same way rather than a paste
    refusing pixels nobody can see. Returns `pixels` itself when nothing
    changes, and never writes into it.
    """
    lookup, _ambiguous = _exact_lookup(palette)
    return _clear_to_transparent(pixels, lookup, palette, None)


@dataclass
class _MatchTally:
    """What an exact match found, accumulated across however many arrays.

    A whole-document conversion has to see every layer before it can refuse:
    reporting "3 pixels have no entry" after checking one of four layers would
    understate it, and refusing on the first layer would hide what the rest
    needed. So the counters live outside the mapping and it adds to them.
    """

    missing_pixels: int = 0
    missing_colors: dict[int, tuple[int, ...]] = field(default_factory=dict)


def _map_to_indices(
    pixels: np.ndarray,
    lookup: dict[int, int],
    tally: _MatchTally | None,
    *,
    hint: np.ndarray | None = None,
    palette: Palette | None = None,
    with_unmatched: bool = False,
):
    """One (h, w, 4) array to (h, w) indices, tallying what it could not place.

    Returns an array whatever it found: a colour with no entry maps to 0 here
    and the caller refuses on the tally, rather than this raising partway
    through a document and leaving the caller to guess how much was checked.
    `with_unmatched` returns `(indices, unmatched)` instead, the mask of those
    pixels, for a caller that places them itself; `tally=None` skips the
    count. The count is one `bincount` over the pixels, never a pass per
    missing colour: a photo against a fixed palette misses millions.

    `hint` is the layer's remembered pre-conversion indices, used only where
    they still encode the pixel's current colour exactly, which makes the
    restored index always correct by construction: the hint can only choose
    among colour-identical entries. Everything else falls back to first-match.

    **The hint is resolved before the tally, and that ordering is a
    requirement rather than an optimisation.** An index past the end of a short
    `PLTE` resolves through `lut_straight` to (0, 0, 0, 0), a colour the
    palette may hold at no index at all; tallying first would refuse a
    conversion the hint can complete exactly.
    """
    resolved = None
    if hint is not None and palette is not None and hint.shape == pixels.shape[:2]:
        resolved = np.all(palette.lut_straight[hint] == pixels, axis=2)

    # Ravelled before np.unique deliberately: `return_inverse`'s shape for a
    # 2-D input differs between numpy versions, and a 1-D input is unambiguous
    # in all of them.
    keys = _as_uint32(pixels).ravel()
    unique, inverse = np.unique(keys, return_inverse=True)
    mapped = np.zeros(unique.shape, dtype=np.uint8)
    found = np.ones(unique.shape, dtype=bool)
    unresolved = None if resolved is None else ~resolved.ravel()
    counts = None
    for position, key in enumerate(unique.tolist()):
        index = lookup.get(key)
        if index is None:
            found[position] = False
            if tally is None:
                continue
            if counts is None:
                counts = np.bincount(
                    inverse.ravel(), weights=unresolved, minlength=len(unique)
                )
            count = int(counts[position])
            if count:
                tally.missing_pixels += count
                tally.missing_colors.setdefault(key, _from_uint32(key))
            continue
        mapped[position] = index
    indices = mapped[inverse].reshape(pixels.shape[:2])
    unmatched = None
    if with_unmatched:
        unmatched = ~found[inverse].reshape(pixels.shape[:2])
        if resolved is not None:
            unmatched &= ~resolved
    if resolved is not None:
        indices = np.where(resolved, hint, indices).astype(np.uint8)
    return (indices, unmatched) if with_unmatched else indices


def indices_for_rgba(pixels: np.ndarray, palette: Palette) -> np.ndarray:
    """Exact-match one loose (h, w, 4) RGBA array into `palette`'s indices.

    The array-level half of `to_indexed`, public because pasting truecolour
    pixels into an indexed document asks precisely the same question of exactly
    the same palette. Two implementations of "which index is this colour"
    would disagree about the duplicate-entry case exactly once, and that case
    is the one that can punch a transparent hole through a sprite.

    Raises `ConversionRefused` if any pixel has no exact entry. The
    duplicate-index warning `to_indexed` produces has no caller here: a
    pasted block carries no index identity to lose, since it arrived as colour.
    """
    lookup, _ambiguous = _exact_lookup(palette)
    tally = _MatchTally()
    indices = _map_to_indices(pixels, lookup, tally)
    if tally.missing_colors:
        raise ConversionRefused(
            tally.missing_pixels, tuple(tally.missing_colors.values())
        )
    return indices


def effective_save_palette(document: Document) -> tuple[Palette | None, int]:
    """The palette this document would save through, and at what depth.

    A document the *program* converted to truecolour on open still saves back
    into the palette it came from, so the palette that matters is not always
    `doc.palette`. Shared by every codec with an indexed mode, so the answer a
    save dialog gets cannot differ by format.
    """
    if (
        document.restore_indexed_on_save
        and document.kind is PixelKind.RGBA8
        and document.former_palette is not None
    ):
        remembered = document.former_save_bit_depth
        return document.former_palette, remembered if remembered is not None else 8
    if document.kind is PixelKind.INDEX8:
        return document.palette, document.save_bit_depth
    return None, 8


@dataclass(frozen=True)
class Writeback:
    """How to encode a truecolour document as the indexed file it came from."""

    indices: np.ndarray
    palette: Palette
    bit_depth: int


def writeback_to_source_palette(
    document: Document, flat: np.ndarray, *, layer: Layer | None = None
) -> Writeback | None:
    """Re-index a flattened truecolour document into the palette it came from.

    For a document whose `restore_indexed_on_save` is set: opening an indexed
    file as truecolour arms it, and so does the user through
    `Image > Save Back as Indexed`. Every explicit conversion to truecolour
    clears it again, which is what stops that command from silently undoing
    itself every time the file is saved.

    Returns `None` rather than raising whenever the writeback cannot happen, so
    the save path chooses a colour type instead of catching an exception. The
    document is never touched: only the encoding differs, and it stays
    truecolour in the editor.

    **The two ways an exact match falls short are not the same answer.** A
    colour with no entry at all means the content has genuinely outgrown the
    palette, so this returns `None` and the file is written as truecolour. A
    colour that exists at more than one index means only that the way back
    cannot tell which of them a pixel came from (the indices are perfectly
    usable, some are just not the ones the file arrived with), so the writeback
    happens anyway. Refusing that case would rewrite the file's whole format to
    avoid renumbering a handful of pixels, which is the larger of the two
    rewrites.

    **It does not warn about the renumbering, because from here it cannot tell
    a real one from a false alarm.** Working from colour, it can see that a
    colour is duplicated in the palette, but not which index the pixel
    originally had, and a pixel already on the lowest of the duplicates comes
    back unchanged. Duplicate palette colours are common in real indexed
    sprites while a pixel actually sitting on the higher duplicate is rare, so
    a colour-based test would be almost all noise, which is how a warning
    that matters gets trained away. `renumbering_warning` answers the real
    question at the one moment the indices are still there to answer it.

    **Both figures describe the fallback**, reached when no remembered indices
    apply. With them the way back is bit-exact and there is nothing to report.

    **`layer` names which layer `flat` is, so the remembered indices can be
    found.** A caller writing one frame per layer (the animated formats) has
    that answer and passes it. A caller handing over a flattened composite does
    not, so the hint is used only where the document has a single layer whose
    remembered shape matches: a composite of several layers has no per-pixel
    index identity to restore, and guessing one would be worse than the
    first-match fallback it replaces.
    """
    if not document.restore_indexed_on_save:
        return None
    if document.kind is not PixelKind.RGBA8:
        return None
    palette = document.former_palette
    if palette is None:
        return None

    hint = None
    if document.former_indices:
        if layer is not None:
            hint = document.former_indices.get(layer.uid)
        elif len(document.layers) == 1:
            hint = document.former_indices.get(document.layers[0].uid)
    if hint is not None and hint.shape != flat.shape[:2]:
        hint = None

    lookup, _ambiguous = _exact_lookup(palette)
    tally = _MatchTally()
    indices = _map_to_indices(flat, lookup, tally, hint=hint, palette=palette)
    if tally.missing_colors:
        return None

    # The document's own `save_bit_depth` is no use here: `validate()` forces a
    # truecolour document to 8, so reading it would widen every 4-bit sprite
    # that made this round trip.
    remembered = (
        document.former_save_bit_depth
        if document.former_save_bit_depth is not None
        else 8
    )
    largest = int(indices.max()) if indices.size else 0
    return Writeback(
        indices=indices,
        palette=palette,
        bit_depth=max(remembered, depth_for(largest, len(palette))),
    )


def renumbering_warning(document: Document) -> str | None:
    """Whether returning this indexed document to its palette would move any
    pixel to a different index, and what to say about it. `None` if not.

    **Asked while the document is still indexed**, which is the only moment the
    answer exists: once it is truecolour the original indices are gone, and a
    test made from colour alone cannot tell a pixel that will genuinely be
    renumbered from one that already sits on the lowest of its duplicates and
    will come back exactly as it left. Counting the second kind as the first
    fires on a large share of real indexed files, of which only a handful
    actually renumber.

    Converting to truecolour is what destroys index identity, so this is also
    the honest moment to say so: the picture will be unchanged either way, but
    a file whose index bytes change is a file rewritten without being edited.

    Two kinds of pixel move: one on a duplicate entry other than the first,
    which first-match lookup cannot return to, and one indexed past the end of
    a short palette, which reads `(0, 0, 0, 0)` and lands wherever that colour
    goes (`_past_end_landing`), unless that is its own index.
    """
    return renumbering_warnings(document)[1]


def renumbering_warnings(document: Document) -> tuple[str | None, str | None]:
    """`renumbering_warning` in two forms: the duplicate-colour part alone,
    then the whole text, which adds the pixels indexed past the palette's end.

    **The first is what opening a file as truecolour announces**; the second is
    the memo the fallback conversion shows. A past-end pixel comes home
    exactly through its remembered index on a save back, so announcing it on
    open would describe a rewrite that does not happen.
    """
    if document.kind is not PixelKind.INDEX8 or document.palette is None:
        return None, None
    palette = document.palette
    lookup, ambiguous = _exact_lookup(palette)
    entries = len(palette)
    duplicates: str | None = None
    if ambiguous:
        counts = palette_ops.index_counts(document)
        # Every duplicate except the first: a pixel on one of these comes back
        # as the first, a pixel on the first comes back as itself.
        used: set[int] = set()
        total = 0
        for key, indices in ambiguous.items():
            for index in sorted(indices)[1:]:
                if index < entries and counts[index]:
                    used.add(key)
                    total += int(counts[index])
        if used:
            duplicates = _ambiguous_sentence(ambiguous, used, total)

    landing = _past_end_landing(palette, lookup)
    moved = sum(
        int(np.count_nonzero((layer.pixels >= entries) & (layer.pixels != landing)))
        for layer in document.layers
    )
    past_end = (
        f"{moved} pixel(s) used an index past the end of the palette, which holds "
        f"no colour for it, so converting back puts them on index {landing}, where "
        "they stay invisible."
        if moved
        else None
    )

    def closed(*sentences: str | None) -> str | None:
        kept = [s for s in sentences if s]
        return " ".join([*kept, _RENUMBERED_CLOSING]) if kept else None

    return closed(duplicates), closed(duplicates, past_end)


_RENUMBERED_CLOSING = "The image looks identical; the indices saved to the file are not."


def _past_end_landing(palette: Palette, lookup: dict[int, int]) -> int:
    """Where converting back with no remembered index puts a pixel indexed
    past the end of `palette`. It reads `(0, 0, 0, 0)` in truecolour, so it
    takes the first entry exactly that (the exact lookup), else the lowest
    transparent entry (`_clear_to_transparent`), else the transparent entry
    `to_indexed` appends at the palette's end (`with_transparent_entry`).
    `lookup` is `_exact_lookup(palette)`'s first part."""
    exact = lookup.get(int(_as_uint32(np.zeros((1, 1, 4), np.uint8))[0, 0]))
    if exact is not None:
        return exact
    transparent = palette.transparent_index
    return transparent if transparent is not None else len(palette)


def _ambiguous_sentence(
    ambiguous: dict[int, tuple[int, ...]], used: set[int], pixel_count: int
) -> str:
    """Say out loud that some indices were renumbered.

    Converting to truecolour destroys index identity, which is the mirror image
    of this program's founding rule and just as real: where a palette holds one
    colour at two indices, the way back cannot tell which one a pixel came
    from. The picture is unchanged and every saved colour is unchanged, but the
    file's bytes are not, and silently rewriting a file the user did not
    change is the behaviour this program exists to avoid, so it is reported
    rather than absorbed.

    Real files do reach this on the fallback path, rarely, and always
    colour-identical. This still
    computes that path's answer; it is consulted only where a layer's
    pre-conversion indices are unavailable, which is where it is the truth.
    """
    pairs = ", ".join(
        f"{min(ambiguous[key])} <- {sorted(ambiguous[key])[1:]}"
        for key in sorted(used)[:3]
    )
    return (
        f"{pixel_count} pixel(s) used a colour that appears at more than one "
        f"palette index, so converting back could not tell which index they "
        f"came from and assigned the lowest ({pairs})."
    )


def _as_uint32(pixels: np.ndarray) -> np.ndarray:
    """View an (h,w,4) uint8 buffer as one integer per pixel.

    Vectorises the lookup: a per-pixel Python loop over a 960x960 sprite is
    nearly a million dictionary hits. The integer is a byte-order-dependent
    packing of the four channels and is never stored or compared against
    anything but another value from this same function.
    """
    return np.ascontiguousarray(pixels).view(np.uint32).reshape(pixels.shape[:2])


def _from_uint32(key: int) -> tuple[int, ...]:
    return tuple(
        int(v) for v in np.array([key], dtype=np.uint32).view(np.uint8)
    )


_Lookup = tuple[dict[int, int], dict[int, tuple[int, ...]]]


def _exact_lookup(palette: Palette) -> _Lookup:
    """Packed colour -> palette index (**first match winning**), and the
    colours for which that choice was not the only one available.

    Duplicates are rarer than a palette's unique-*triple* count suggests,
    because the key carries alpha: a Doom palette's transparent index can
    duplicate another entry's RGB but not its RGBA, so those two never collide
    here. Genuine all-four-channel duplicates do occur in real sprites (the
    generated test corpus tags such files `renumbers`), and where a pixel used the
    higher index, this lookup alone cannot know that. Hence the second return
    value: on the fallback path, where the layer's pre-conversion indices are
    unavailable, the caller warns rather than renumbering silently.
    """
    keys = np.ascontiguousarray(palette.entries).view(np.uint32).ravel().tolist()
    lookup: dict[int, int] = {}
    everywhere: dict[int, list[int]] = {}
    for index, key in enumerate(keys):
        lookup.setdefault(key, index)
        everywhere.setdefault(key, []).append(index)
    ambiguous = {
        key: tuple(indices)
        for key, indices in everywhere.items()
        if len(indices) > 1
    }
    return lookup, ambiguous
