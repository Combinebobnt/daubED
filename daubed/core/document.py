"""The in-memory document: size, palette, layers, grAb offsets, and the
provenance needed to save a file back the way it came in.

`selection` was omitted rather than stubbed until something populated it (a
field typed `object | None` that nothing sets is a lie about what the model
guarantees) and now arrives fully formed, on the same terms `history` did:
one per document, settable only through the recorded commands, and `None`
rather than "everything" when there is no selection. Those last two are not
the same state, and the difference is what Deselect's enabled state and the
paint tools' no-clipping fast path are both reading.

`SourceInfo` deliberately does not import daubed.io (dependencies run
strictly downward), so ancillary chunks live here as format-neutral
(name, payload) pairs and io/png_doc.py converts at the boundary. It also
drops the per-chunk `crc_ok` flag on purpose: repair-on-resave is the policy
and the writer recomputes every CRC regardless, so carrying the flag would
only invite someone to "restore" a bad CRC later.

`validate()` is meant to be called on both sides of every file operation. The
whole premise of the program is never corrupting a file on save, and a cheap
invariant check at exactly that boundary is what that premise argues for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from daubed.core.color_profile import ColorProfile
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import BlendMode, Layer, PixelKind, blend_mode_label
from daubed.core.layer_transform import LayerTransform
from daubed.core.layer_tree import LayerGroup, check_tree, compositing_context_start
from daubed.core.merge_rounding import MergeRefused, rounding_culprit
from daubed.core.palette import Palette
from daubed.core.resolution import PHYS_CHUNK_TYPE, Resolution, ResolutionUnit
from daubed.core.selection import Selection

#: Which ancillary chunks a given kind of edit invalidates.
#:
#: Lives here rather than in the corpus harness so classification and
#: behaviour cannot diverge: the harness imports it back. Keyed by kind of
#: edit, because that is the direction the save path asks the question in
#: ("I promoted the colour type; what must I drop?").
#:
#: "colour type change" is the entry the first chunk survey missed, and it is
#: load-bearing: sBIT's payload length is colour-type-dependent (3 bytes on
#: indexed, 4 on RGBA), so passing it through verbatim across a promotion
#: writes a malformed PNG. A corpus round trip cannot catch that, since it
#: never changes a file's colour type.
#:
#: "flattened to a still" is unconditional rather than triggered by a colour
#: type or bit depth decision: a plain PNG has no frame concept at all, so a
#: document carrying acTL/fcTL/fdAT loses them the moment it is saved to
#: `.png`, regardless of what else changes.
#:
#: "greyscale depth change" is separate from "bit depth change" because a
#: greyscale `bKGD` is a sample *at the image bit depth*, unlike the indexed
#: one-byte form, so promoting a sub-8-bit greyscale file to 8 bits invalidates
#: it too.
#:
#: "palette edit" means one that breaks what an index names: a change of entry
#: count, or a remap or Convert to Indexed
#: (`Document.indices_renumbered_since_load`).
#: A same-length recolour in place (Recolour Palette, Convert to sRGB, Load
#: Palette attached) keeps every index, so bKGD and hIST still hold and pass
#: through; a reorder remaps them instead.
INVALIDATED_BY: dict[str, tuple[str, ...]] = {
    "bit depth change": ("sBIT",),
    "greyscale depth change": ("sBIT", "bKGD"),
    "palette edit": ("tRNS", "bKGD", "hIST"),
    "colour type change": ("sBIT", "hIST", "bKGD"),
    "resize": (PHYS_CHUNK_TYPE,),
    "orientation change": ("eXIf",),
    "colour space change": ("iCCP", "sRGB", "gAMA", "cHRM"),
    "flattened to a still": ("acTL", "fcTL", "fdAT"),
}


#: Document-level fields `set_document_field` will set, and therefore the ones
#: a parametric undo item can replay. Only what something actually sets.
#:
#: **Not the same list as `DocumentScalars`**, which names its three fields
#: explicitly and covers what a colour-kind *conversion* has to move as a unit.
#: The two overlap on `palette` and are otherwise unrelated, so adding a field
#: here changes nothing about what a conversion records.
DOCUMENT_SCALAR_FIELDS = (
    "palette",
    "selection",
    "offsets",
    "loop_count",
    "layer_groups",
    "former_palette",
)

#: Merge Down's refusal when a blend mode would magnify the merged pair's
#: 8-bit rounding into a visible change; `core/merge_rounding.py` measures it.
MERGE_DOWN_ROUNDING_REFUSAL = (
    'cannot merge layer {index} down: "{name}" uses the {mode} blend mode, '
    "which magnifies the small rounding a merge makes, so the merged result "
    'would visibly differ from what is on screen. Set "{name}" to Normal or '
    "hide it while merging if that difference is acceptable."
)


def edits_invalidating(chunk_type: str) -> tuple[str, ...]:
    """The inverse view: which kinds of edit invalidate this chunk."""
    return tuple(
        kind for kind, chunks in INVALIDATED_BY.items() if chunk_type in chunks
    )


@dataclass
class SourceInfo:
    """How the document arrived, so it can leave the same way.

    Format-neutral by design: `ancillary` holds (name, payload) pairs rather
    than any file-format's chunk type.
    """

    color_type: int
    bit_depth: int
    chunk_order: tuple[str, ...] = ()
    ancillary: tuple[tuple[str, bytes], ...] = ()
    normalized: bool = False
    path: str | None = None
    # The palette exactly as read from the file, set once at load time. Lets
    # the save path tell a palette edit from an untouched round trip, and an
    # edit that kept the entry count from one that did not, which is what
    # INVALIDATED_BY's "palette edit" -> bKGD/hIST drop needs to answer
    # honestly. None for a truecolour source, which never had a palette to
    # compare against.
    loaded_palette: Palette | None = None


@dataclass
class Document:
    """An editable image: one pixel kind, one palette, a stack of layers.

    Layer order is bottom-first: `layers[0]` is the bottom of the stack. The
    Layers panel displays the reverse; the model does not.
    """

    size: Size
    kind: PixelKind
    layers: list[Layer]
    palette: Palette | None = None
    save_bit_depth: int = 8
    active_index: int = 0
    offsets: Point | None = None  # grAb sprite offsets, if the file carried any
    # Physical resolution, the typed view over a `pHYs` chunk kept verbatim in
    # `source.ancillary`: exactly `offsets`' arrangement over `grAb`, and the
    # field is authoritative at save time, so there is no "which wins"
    # question. Absent from DOCUMENT_SCALAR_FIELDS because no command edits it.
    resolution: Resolution | None = None
    # The colour space the stored numbers claim, or None for untagged (which
    # every viewer reads as sRGB). The typed view over the colour chunks kept
    # verbatim in `source.ancillary` for a PNG, and the only record of an
    # embedded profile for a JPEG, WebP, AVIF or TIFF, which keep no source.
    # A label: nothing reads it to change how pixels are shown or edited.
    # Absent from DOCUMENT_SCALAR_FIELDS because editing it moves the chunks
    # with it, which is structural; it travels in `DocumentScalars` instead.
    color_profile: ColorProfile | None = None
    # None means "no selection", which is deliberately not the same value as
    # a selection covering the whole document: paint tools take a cheaper path
    # for the former, and Deselect is enabled by exactly this difference.
    selection: Selection | None = None
    source: SourceInfo | None = None
    # What this document was before a convert-to-truecolour, so converting back
    # needs no dialog and is exactly reversible. Deliberately not on
    # `SourceInfo`: that describes how the document arrived from a file, and a
    # palette retained across a live in-session conversion is current editable
    # state rather than provenance. The bit depth has to travel with it:
    # `validate()` forces a truecolour document to 8, so a 4-bit sprite
    # converted and converted back would otherwise come home 8-bit, which is
    # exactly the unrequested rewrite this program exists to avoid. In
    # DOCUMENT_SCALAR_FIELDS because Convert to sRGB converts it along with
    # the pixels it describes, through `commands.convert_to_srgb`.
    former_palette: Palette | None = None
    former_save_bit_depth: int | None = None
    # The order taking the palette this document was loaded with to the palette
    # it holds now, when that relationship is a pure permutation. It lets the
    # save path remap bKGD and permute hIST instead of dropping them, which is
    # the one palette edit that moves indices and still has an exact answer.
    #
    # A tuple rather than an ndarray: a frozen `DocumentScalars` holding an
    # array is still mutable in place, and an aliased array edited later would
    # rewrite a history record. It is a `DocumentScalars` field too, so undo
    # restores it by construction.
    #
    # **A hint, never an authority.** No other edit is asked to clear it, since
    # a discipline every future palette command has to remember is one that
    # rots silently; the save path re-derives the permuted palette from it and
    # compares, so a stale order simply fails to verify and falls back to the
    # drop.
    palette_order_since_load: tuple[int, ...] | None = None
    # Whether any edit since load has replaced every layer with indexed ones on
    # a different palette: a reorder, a remap, Convert to Indexed. After one,
    # an index may no longer name the entry it named in the file, so bKGD and
    # hIST cannot pass through a same-length palette unchanged (a reorder
    # still remaps them through the order above). An in-place recolour keeps
    # every index, never sets it, and keeps both chunks.
    #
    # **Set in one place, `commands.replace_all_layers`, never by the commands
    # themselves**, so a future renumbering command cannot forget it: that is
    # the only edit that swaps layers and palette together. Sticky until undo,
    # which restores it as a `DocumentScalars` field. A false positive costs
    # only the drop that was the rule before; a false negative writes a bKGD
    # naming the wrong colour. `former_palette` is bound by the same rule: it
    # is what a save-back writes, so an edit to it must stay entry by entry
    # (as Convert to sRGB's is) or go through `replace_all_layers`.
    indices_renumbered_since_load: bool = False
    # What the way back will cost, worked out at the one moment the answer
    # exists: while the document is still indexed and the original indices are
    # still there to compare against. `to_indexed` reads it rather than asking
    # from colour, which cannot tell a pixel that will really move index from
    # one already sitting on the lowest of its duplicates. Derived from
    # content rather than being content, hence compare=False.
    former_renumbering_warning: str | None = field(default=None, compare=False)
    # The indices each layer held before a convert-to-truecolour, keyed by the
    # *new* layer's uid, so converting back can return a pixel to the index it
    # actually came in on rather than to the lowest index sharing its colour.
    #
    # **A hint, never an authority**, the same arrangement as
    # `palette_order_since_load` above and for the same reason. The restore
    # rule is the exact inverse of `to_rgba`: a remembered index is used only
    # where `palette.lut_straight[remembered]` still equals the pixel's current
    # RGBA on all four channels, so the hint can only ever choose among
    # colour-identical indices and cannot be wrong, only unhelpful. A pixel
    # edited after the conversion simply stops matching and falls back, with
    # nothing to invalidate by hand.
    #
    # Keyed by uid rather than by position because a positional tuple
    # misaligns the moment a layer is added, deleted or reordered; a layer with
    # no entry just has no hint. The arrays are stored read-only: the old
    # layers live on in the undo record, and an aliased array edited later
    # would rewrite history.
    former_indices: dict[int, np.ndarray] | None = field(
        default=None, compare=False
    )
    # Whether the save path should put this document back into
    # `former_palette` when that palette still covers every pixel. Armed by
    # opening an indexed file as truecolour, and by the user directly through
    # `Image > Save Back as Indexed`. *Cleared* by every explicit conversion
    # to truecolour, which is what still stops that command from silently
    # undoing itself at the next save. A choice about how the next save
    # encodes rather than content, hence compare=False; deliberately not a
    # `DocumentScalars` field, because undo restores `kind` and the save
    # guard tests that.
    restore_indexed_on_save: bool = field(default=False, compare=False)
    warnings: list[str] = field(default_factory=list)
    # None means this document is not an animation; 0 means loop forever, in
    # both APNG's and GIF's own sense of that value. In DOCUMENT_SCALAR_FIELDS
    # because Image > Animation Properties edits it, through
    # `commands.set_loop_count`.
    loop_count: int | None = None
    # The GIF logical-screen background index this document arrived carrying,
    # or None for a document that is not a GIF-origin animation or whose load
    # could not place the index unambiguously. Absent from
    # DOCUMENT_SCALAR_FIELDS because no command edits it.
    background_index: int | None = None
    # Set by a multi-frame GIF load, which keeps no `source` to mark itself with;
    # `apng_doc.arrived_from_animation` says why. Absent from DOCUMENT_SCALAR_FIELDS.
    from_animated_gif: bool = False
    # Set by a multi-frame animated WebP load, which keeps no `source` either;
    # a sibling of the GIF flag rather than a rename of it, so no `.daub`
    # manifest migration. Absent from DOCUMENT_SCALAR_FIELDS.
    from_animated_webp: bool = False
    # The (width, height) of every other size in the Windows icon or cursor
    # this document was opened from, or None. An icon or cursor save writes one
    # size only, so its `losses` names these; that save then clears the field,
    # since the file it wrote holds no others. Provenance rather than content,
    # and absent from DOCUMENT_SCALAR_FIELDS because no command edits it.
    other_icon_sizes: tuple[tuple[int, int], ...] | None = None
    revision: int = 0
    # Always present rather than optional: every caller would otherwise carry a
    # `if history is not None` branch that is never the interesting case, and a
    # document whose edits are not recorded is not a state this program wants
    # to be able to be in. compare=False keeps two documents comparable by
    # content; repr=False keeps a document's repr readable.
    history: HistoryStack = field(
        default_factory=HistoryStack, compare=False, repr=False
    )
    layer_groups: tuple[LayerGroup, ...] = ()
    # Selecting a group keeps active_index on its topmost member for layer-only readers.
    active_group: int | None = field(default=None, compare=False)
    collapsed_groups: frozenset[int] = field(default_factory=frozenset, compare=False)

    # ------------------------------------------------------------------
    # Derived state
    # ------------------------------------------------------------------

    @property
    def active_layer(self) -> Layer:
        return self.layers[self.active_index]

    @property
    def rect(self) -> Rect:
        return Rect.from_size(self.size)

    def layer_index_by_uid(self, uid: int) -> int | None:
        for i, layer in enumerate(self.layers):
            if layer.uid == uid:
                return i
        return None

    def touch(self) -> None:
        """Mark the document as changed, mirroring `Layer.touch()`.

        Public because the history tiers restore layer lists and document
        scalars from outside this class and have to say so; the compositor's
        staleness fingerprint reads `revision`, so an edit that skipped this
        would leave the old pixels on screen.
        """
        self.revision += 1

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def max_index_in_use(self) -> int:
        """The largest palette index any layer's pixels actually use, or 0
        for an empty document. Read-only: derived from content, so it does
        not join the mutating-methods-need-a-command discovery test."""
        max_index = 0
        for layer in self.layers:
            if layer.pixels.size:
                max_index = max(max_index, int(layer.pixels.max()))
        return max_index

    def required_bit_depth(self) -> int:
        """The smallest save bit depth that can represent this document
        without masking anything away.

        Both constraints matter for indexed images: the largest index in use
        must fit, and the PNG spec also caps the palette at 2**depth entries.
        """
        if self.kind is not PixelKind.INDEX8:
            return 8
        entries = len(self.palette) if self.palette is not None else 0
        return depth_for(self.max_index_in_use(), entries)

    def sync_save_bit_depth(self) -> str | None:
        """Promote `save_bit_depth` if the content has outgrown it.

        Never narrows: a 4-bit file that happens to use only two colours
        stays 4-bit, because rewriting a file's format because it *could* be
        smaller is the helpful-rewrite behaviour this project exists to avoid.
        Returns a warning string if it promoted, else None. Called by the save
        path before validate().

        The required depth rises only with the palette's length, because every
        valid index is already below it, so no paint tool can outgrow it. A
        command that lengthens the palette records the promotion itself, and
        the save path's call here is the belt to that.
        """
        needed = self.required_bit_depth()
        if needed <= self.save_bit_depth:
            return None
        message = (
            f"save bit depth promoted from {self.save_bit_depth} to {needed}: "
            f"the image no longer fits {self.save_bit_depth} bits. Chunks "
            f"invalidated: {', '.join(INVALIDATED_BY['bit depth change'])}"
        )
        self.save_bit_depth = needed
        self.warnings.append(message)
        self.touch()
        return message

    def validate(self) -> None:
        """Raise ValueError on the first broken invariant.

        Cheap, and called on both sides of every file operation.
        """
        if not self.layers:
            raise ValueError("document has no layers")
        if not 0 <= self.active_index < len(self.layers):
            raise ValueError(
                f"active_index {self.active_index} outside 0..{len(self.layers) - 1}"
            )

        check_tree(self.layers, self.layer_groups, self.kind)
        for layer in self.layers:
            if layer.size != self.size:
                raise ValueError(
                    f"layer {layer.name!r} is {layer.size.w}x{layer.size.h}, "
                    f"document is {self.size.w}x{self.size.h}"
                )
            if layer.kind is not self.kind:
                raise ValueError(
                    f"layer {layer.name!r} is {layer.kind.value}, document is "
                    f"{self.kind.value}: pixel kind is uniform per document"
                )
            if not 0.0 <= layer.opacity <= 1.0:
                raise ValueError(
                    f"layer {layer.name!r} has opacity {layer.opacity}, outside 0..1"
                )

        if self.kind is PixelKind.INDEX8:
            if self.palette is None:
                raise ValueError("an indexed document must have a palette")
            for layer in self.layers:
                if layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL:
                    raise ValueError(
                        f"layer {layer.name!r} has opacity/blend set, but indexed "
                        "documents do not blend. Convert to truecolour first"
                    )
            needed = self.required_bit_depth()
            if self.save_bit_depth < needed:
                raise ValueError(
                    f"save_bit_depth {self.save_bit_depth} cannot represent this "
                    f"document (needs {needed}); call sync_save_bit_depth()"
                )
        else:
            if self.palette is not None:
                raise ValueError(
                    "a truecolour document must not carry a palette: indices "
                    "are authoritative only in indexed documents"
                )
            if self.save_bit_depth != 8:
                raise ValueError(
                    f"save_bit_depth for a truecolour document must be 8, got "
                    f"{self.save_bit_depth}"
                )

        if self.resolution is not None:
            if self.resolution.x <= 0 or self.resolution.y <= 0:
                raise ValueError(
                    f"resolution must be positive, got "
                    f"{self.resolution.x}x{self.resolution.y}"
                )
            if not isinstance(self.resolution.unit, ResolutionUnit):
                raise ValueError(
                    f"resolution unit must be a ResolutionUnit, got "
                    f"{self.resolution.unit!r}"
                )

        if self.selection is not None:
            # Every tool clamps before it builds a selection, so a violation
            # here is a programming error rather than something a user can
            # provoke, which is exactly what validate() is for. Without it a
            # stray selection surfaces as an out-of-range index deep inside a
            # paint loop, one call away from the code that put it there.
            bounds = self.selection.bounds
            if bounds.intersect(self.rect) != bounds:
                raise ValueError(
                    f"selection bounds {bounds} escape the document "
                    f"({self.size.w}x{self.size.h})"
                )
            if self.selection.coverage is not None and self.palette is not None:
                raise ValueError(
                    "a feathered selection needs a truecolour document: an "
                    "indexed pixel cannot take a fraction of an edit"
                )

    # ------------------------------------------------------------------
    # Layer stack operations
    # ------------------------------------------------------------------

    def add_layer(self, layer: Layer, index: int | None = None) -> int:
        """Insert a layer and make it active. Default position is directly
        above the active layer, which is what every editor does."""
        if layer.size != self.size:
            raise ValueError(
                f"layer is {layer.size.w}x{layer.size.h}, document is "
                f"{self.size.w}x{self.size.h}"
            )
        if layer.kind is not self.kind:
            raise ValueError(
                f"layer is {layer.kind.value}, document is {self.kind.value}"
            )
        if index is None:
            index = self.active_index + 1
        index = max(0, min(index, len(self.layers)))
        self.layers.insert(index, layer)
        self.active_index = index
        self.touch()
        return index

    def can_add_blank_layer(self) -> bool:
        """Whether an empty layer has a meaningful value to be filled with.

        Truecolour: always (transparent black). Indexed: only if the palette
        has an index that composites as transparent. Without one there is no
        "empty", and the caller must disable the command rather than pick a
        colour on the user's behalf.
        """
        if self.kind is not PixelKind.INDEX8:
            return True
        return (
            self.palette is not None and self.palette.transparent_index is not None
        )

    def blank_layer(self, name: str | None = None) -> Layer:
        """A new empty layer sized and typed for this document, not yet added.

        **An indexed blank layer is filled with the palette's transparent
        index, never with zero.** The two coincide in plenty of palettes and
        differ in plenty of others, and where they differ a zero fill paints
        index 0 over the entire document, silently, because such a layer
        composites, validates and saves perfectly well. It is only wrong on
        screen.

        The default name counts layers rather than reusing "Layer", so two rows
        in the panel can be told apart.
        """
        if name is None:
            name = f"Layer {len(self.layers) + 1}"
        if self.kind is PixelKind.INDEX8:
            if not self.can_add_blank_layer():
                raise ValueError(
                    "this palette has no transparent index, so an empty layer "
                    "would have to be filled with an opaque colour"
                )
            assert self.palette is not None  # guaranteed by can_add_blank_layer
            pixels = np.full(
                (self.size.h, self.size.w),
                self.palette.transparent_index,
                dtype=np.uint8,
            )
        else:
            pixels = np.zeros((self.size.h, self.size.w, 4), dtype=np.uint8)
        return Layer(pixels=pixels, name=name)

    def remove_layer(self, index: int) -> Layer:
        """Remove and return a layer. The last one cannot be removed: a
        document with no layers has no valid state to be in."""
        self.check_index(index)
        if len(self.layers) == 1:
            raise ValueError("cannot remove the only layer in a document")
        removed = self.layers.pop(index)
        if self.active_index >= len(self.layers):
            self.active_index = len(self.layers) - 1
        elif self.active_index > index:
            self.active_index -= 1
        self.touch()
        return removed

    def move_layer(self, from_index: int, to_index: int) -> None:
        """Reorder, keeping the moved layer active so the panel selection
        follows it rather than jumping to whatever slid into its slot."""
        self.check_index(from_index)
        to_index = max(0, min(to_index, len(self.layers) - 1))
        if from_index == to_index:
            return
        layer = self.layers.pop(from_index)
        self.layers.insert(to_index, layer)
        self.active_index = to_index
        self.touch()

    def duplicate_layer(self, index: int) -> int:
        """Copy a layer directly above itself, as a *new* layer (new uid)."""
        self.check_index(index)
        copy = self.layers[index].duplicate()
        self.layers.insert(index + 1, copy)
        self.active_index = index + 1
        self.touch()
        return self.active_index

    def merge_down_refusal(self, index: int) -> str | None:
        """Why `merge_down(index)` would refuse, or None if it would not.

        A query, so a caller with something to do before the merge (landing a
        live tool) can find a refusal out first and leave everything as it
        was. `merge_down` raises exactly this text.
        """
        self.check_index(index)
        if index == 0:
            return "the bottom layer has nothing to merge down into"

        lower, upper = self.layers[index - 1 : index + 1]
        if lower.group_uid != upper.group_uid:
            return f"cannot merge layer {index} down: the layer below is in a different layer group"
        pair_is_plain = lower.blend_mode is upper.blend_mode is BlendMode.NORMAL
        if not pair_is_plain and index - 1 != compositing_context_start(self, lower):
            scope = "compositing context" if lower.group_uid is not None else "stack"
            return (
                f"cannot merge layer {index} down: a blend mode other than "
                "Normal is involved and there are layers beneath the pair, so "
                "the merged result would not match what is on screen: blend "
                f"modes are not associative. Merge from the bottom of the {scope} "
                "upwards, or set both layers to Normal first."
            )
        if self.kind is PixelKind.INDEX8:
            return None
        culprit = rounding_culprit(self, (index - 1, index), index - 1)
        if culprit is None:
            return None
        return MERGE_DOWN_ROUNDING_REFUSAL.format(
            index=index, name=culprit.name, mode=blend_mode_label(culprit.blend_mode)
        )

    def merge_down(self, index: int) -> Layer:
        """Composite layer `index` onto the one below it, replacing both.

        The merged layer stores the two layers flattened in isolation, with
        their opacity and blend mode baked in. Source-over is associative
        before rounding, so a Normal pair can be collapsed in isolation.
        A non-Normal pair above the bottom of its compositing context is refused:
        the isolated pair would lose the real backdrop the blend depends on.

        Storing a truecolour pair as straight RGBA8 can shift the
        recomposited picture by two premultiplied steps even with Normal
        blending. Where a blend mode above the pair, or on a group containing
        it, would magnify that past two steps, the merge refuses too; this
        refusal depends on pixels, so it can appear after a live tool lands.
        Raises `MergeRefused`, a `ValueError`, with nothing changed; the
        bottom layer stays a plain `ValueError`, a caller bug.
        """
        if reason := self.merge_down_refusal(index):
            raise ValueError(reason) if index == 0 else MergeRefused(reason)

        lower = self.layers[index - 1]
        pair = [lower, self.layers[index]]
        if self.kind is PixelKind.INDEX8:
            assert self.palette is not None  # guaranteed by validate()
            merged_pixels = flatten_indices(pair, self.size, self.palette)
        else:
            merged_pixels = flatten_rgba(pair, self.size)

        # No `frame=`: two frames merged are neither one, so no delay carries over.
        merged = Layer(
            pixels=merged_pixels, name=lower.name, locked=lower.locked, group_uid=lower.group_uid
        )
        self.layers[index - 1 : index + 1] = [merged]
        self.active_index = min(index - 1, len(self.layers) - 1)
        self.touch()
        return merged

    def flatten(self) -> Layer:
        """Replace the whole stack with the one layer it composites to.

        The pixels are `save_flatten`'s, the function display and save call,
        so the result is what was on screen with no rounding step between.
        Repeating `merge_down` would not be: it rounds each truecolour pair to
        8 bits before compositing it with the rest of the stack, which can
        shift partially transparent pixels in the result.

        Otherwise it mirrors `merge_down`: hidden layers contribute nothing
        and are dropped, opacity and blend mode are baked in and the result is
        plain, and it keeps the bottom layer's name and lock. No blend-mode
        refusal is needed, because a composite taken from the bottom of the
        stack is exact whatever the modes are.
        """
        if len(self.layers) < 2:
            raise ValueError("a document with one layer has nothing to flatten")
        bottom = self.layers[0]
        # No `frame=`: a flattened stack is one still picture, not frame 0.
        merged = Layer(
            pixels=save_flatten(self), name=bottom.name, locked=bottom.locked
        )
        self.layers[:] = [merged]
        self.active_index = 0
        self.touch()
        return merged

    def set_layer_field(self, index: int, name: str, value) -> bool:
        """Set a scalar field on a layer, bumping the document revision only
        if the layer actually changed."""
        self.check_index(index)
        changed = self.layers[index].set_field(name, value)
        if changed:
            self.touch()
        return changed

    def transform_layer(self, index: int, transform: LayerTransform) -> None:
        """Flip, turn or wrap one layer's pixels in place, leaving every
        other layer, the size, the sprite offset and the selection alone.

        The per-layer permutation `LayerTransformItem` replays in both
        directions. **The layer keeps its uid**, unlike whole-image geometry,
        which swaps in replacement layers: the Layers panel row, Frame View
        and every older history item for this layer find it by uid, and a
        permutation of its cells needs nothing stored to undo it. The pixel
        buffer itself is a fresh array, as a snapshot undo's is, so nothing
        may rely on its identity. A quarter turn of a non-square layer raises
        `ValueError` before anything changes.
        """
        self.check_index(index)
        layer = self.layers[index]
        layer.pixels = transform.applied(layer.pixels)
        layer.touch()
        self.touch()

    def set_document_field(self, name: str, value) -> bool:
        """Set a document-level field generically, the way `set_layer_field`
        sets a layer's: the entry point the parametric undo tier replays a
        palette edit through.

        Deliberately a very short list. A field here that nothing ever sets is
        a claim about the model that the model does not keep, and the same
        reasoning kept `history` and `selection` out of this class until
        something populated them.
        """
        if name not in DOCUMENT_SCALAR_FIELDS:
            raise KeyError(f"{name!r} is not a settable document field")
        if getattr(self, name) == value:
            return False
        setattr(self, name, value)
        self.touch()
        return True

    def check_index(self, index: int) -> None:
        """Raise IndexError unless `index` names a layer. Public so a caller
        that has to read a layer *before* mutating it (which every recorded
        command does, to capture the before state) can fail the same way this
        class does rather than with its own message."""
        if not 0 <= index < len(self.layers):
            raise IndexError(
                f"layer index {index} outside 0..{len(self.layers) - 1}"
            )


def blank_fill_index(palette: Palette, white_background: bool) -> tuple[int, str | None]:
    """Which index a blank indexed layer is filled with, and what to say about
    it. Returns `(index, warning_or_None)`.

    White first, and only on an *exact* four-channel match: a nearest-colour
    search is what punches holes in sprites, since a Doom palette's transparent
    index (usually 247, which repeats the black at index 0) can duplicate an opaque
    colour. Then
    the transparent index, so a blank document is actually blank. Then index
    0, which is a warning rather than a refusal: a fully opaque palette is a
    legitimate texture-work palette, and the consequence (`can_add_blank_layer`
    is False, so Add Layer greys out) is worth saying rather than worth
    forbidding.

    This does not contradict Canvas Size offering Transparent alone on an
    indexed document. That refuses because it would map an arbitrary colour,
    chosen with no reference to this document, onto the nearest entry beside
    existing pixels. Here there are no existing pixels, nothing is matched by
    proximity, and index 0 is a definite entry of a palette the user picked.

    Qt-free and separate from `blank_document` so a dialog can describe the
    outcome without building a document, which is what keeps the warning it
    shows and the fill it gets from drifting apart.
    """
    if white_background:
        white = palette.index_of((255, 255, 255, 255))
        if white is not None:
            return white, None

    transparent = palette.transparent_index
    if transparent is not None:
        if white_background:
            return transparent, (
                f"This palette has no white entry, so the background is the "
                f"transparent index {transparent} instead."
            )
        return transparent, None

    return 0, (
        "This palette has no transparent entry, so the background is opaque "
        "colour 0 and new layers cannot be added to this image."
    )


def blank_document(
    size: Size, white_background: bool = False, *, palette: Palette | None = None
) -> Document:
    """A new document with one layer: truecolour, or indexed when given a
    palette. Transparent or opaque white, as far as the palette allows.

    Module-level rather than a `Document` method: it mutates nothing, so
    putting it on the class would sit oddly against the test that discovers
    `Document`'s mutating methods from source and requires each to carry a
    recorded command in `core/history/commands.py`. `source=None` is legal:
    `choose_color_type` takes the no-provenance branch on save.

    The indexed branch takes the narrow `save_bit_depth` a one-colour image
    needs rather than 8: `sync_save_bit_depth` promotes on demand the moment
    the user paints a higher index.
    """
    if palette is not None:
        fill, warning = blank_fill_index(palette, white_background)
        pixels = np.full((size.h, size.w), fill, dtype=np.uint8)
        doc = Document(
            size=size,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="Background")],
            palette=palette,
            save_bit_depth=depth_for(fill, len(palette)),
            active_index=0,
        )
        if warning is not None:
            doc.warnings.append(warning)
        doc.validate()
        return doc

    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    if white_background:
        pixels[:, :, :3] = 255
        pixels[:, :, 3] = 255
    doc = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=None,
        save_bit_depth=8,
        active_index=0,
    )
    doc.validate()
    return doc


def depth_for(max_index: int, entries: int) -> int:
    """The smallest PNG bit depth holding `max_index` out of `entries` colours.

    Both halves matter, and the second one is the load-bearing half for callers
    working from a loose array rather than a document: the spec caps the palette
    at 2**depth entries, and `png_codec.encode` does not check that, so a depth
    chosen from the largest index alone can write a spec-invalid PLTE.
    """
    for depth in (1, 2, 4, 8):
        if max_index < (1 << depth) and entries <= (1 << depth):
            return depth
    return 8


def save_flatten(
    doc: Document, rect: Rect | None = None, out: np.ndarray | None = None
) -> np.ndarray:
    """Flatten a document to the single buffer that gets written to a file.

    A thin dispatch over the exact reference in core.flatten, including the
    group's contribution to the whole stack. Indexed display uses the same
    reference, and truecolour display is tested against it.
    """
    if doc.kind is PixelKind.INDEX8:
        if doc.palette is None:
            raise ValueError("an indexed document must have a palette to flatten")
        return flatten_indices(
            doc.layers, doc.size, doc.palette, rect, out, groups=doc.layer_groups
        )
    return flatten_rgba(doc.layers, doc.size, rect, out, groups=doc.layer_groups)


def choose_color_type(doc: Document, flat: np.ndarray) -> int:
    """Pick the PNG colour type to save as, given the flattened pixels.

    Two rules, in tension, and both matter:

    - **Never widen the format the content did not require.** An RGB file
      opened and saved untouched must stay RGB. Widening it to RGBA rewrites
      a file the user did not change.
    - **Never narrow it when that would damage the content.** An RGB file
      painted with alpha is promoted to RGBA; an RGBA file stays RGBA even if
      it happens to be fully opaque, because narrowing it would be the same
      unrequested rewrite in the other direction.

    A greyscale source (0 or 4) that is still grey (`is_all_grey`) goes back
    as greyscale under the same two rules; once painted with colour it leaves
    as truecolour, and a type 4 source always keeps its alpha channel.

    Takes the flattened array as a parameter rather than flattening itself, so
    the corpus gate does not do thousands of redundant flattens.
    """
    if doc.kind is PixelKind.INDEX8:
        return 3
    has_alpha = bool(flat.shape[2] == 4 and (flat[:, :, 3] != 255).any())
    source_type = doc.source.color_type if doc.source is not None else None
    # Only a greyscale source reads `all_grey`, so no other save pays the scan.
    all_grey = source_type in (0, 4) and is_all_grey(flat)
    return truecolour_color_type(source_type, has_alpha, all_grey)


def truecolour_color_type(source_type: int | None, has_alpha: bool, all_grey: bool) -> int:
    """`choose_color_type`'s rule for a truecolour document, from facts about
    the pixels rather than the pixels themselves, so a multi-frame save can
    gather them over every frame and still reach the same answer."""
    if source_type == 2:
        return 6 if has_alpha else 2
    if source_type == 6:
        return 6
    if source_type in (0, 4):
        if all_grey:
            return 4 if source_type == 4 or has_alpha else 0
        if source_type == 4:
            return 6
    # No provenance, or a greyscale source painted with colour: pick the
    # narrowest type that holds the content.
    return 6 if has_alpha else 2


def is_all_grey(flat: np.ndarray) -> bool:
    """Whether R == G == B over every pixel of an RGBA buffer that has any
    alpha. A fully transparent pixel's colour is invisible leftover from
    whatever last touched it, so it does not count against greyness."""
    visible = flat[:, :, 3] > 0
    red = flat[:, :, 0][visible]
    return bool(
        (red == flat[:, :, 1][visible]).all() and (red == flat[:, :, 2][visible]).all()
    )
