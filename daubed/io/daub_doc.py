"""Document <-> `.daub` bridge: the layered native document format.

PNG flattens by definition, so it is not somewhere a layer stack can live.
This format is where one does. It mirrors `png_doc.py`'s shape deliberately,
`document_from_daub`/`document_to_daub` either side of `load`/`save`, so
there is one arrangement to learn rather than two.

**A zip of PNGs plus a JSON manifest**, not a serialised object graph. One PNG
per layer through the codec the corpus gate already proves, so pixel
correctness is inherited rather than re-earned, and every layer stays
independently inspectable with an unzip. JSON rather than pickle because a
format whose thesis is provable non-loss has to be auditable, and because a
pickle breaks the moment a dataclass in `core/` gains a field.

    sprite.daub
    |-- mimetype                    first member, stored uncompressed
    |-- manifest.json               everything that is not pixels or a blob
    |-- layers/000.png              bottom layer; layers[0]
    |-- layers/001.png
    |-- source/ancillary/000.bin    verbatim PNG chunk payloads
    |-- color_profile/iccp.bin      a PNG `iCCP` payload, verbatim
    |-- color_profile/icc.bin       an ICC profile no `iCCP` payload yields
    |-- former/000.bin              pre-conversion indices, per layer
    |-- selection/mask.bin          only when the selection carries a mask
    `-- selection/coverage.bin      only when the selection is feathered

**`SourceInfo` is the headline requirement, not an extra.** A document carries
`color_type`, `bit_depth`, `chunk_order` and arbitrary `(name, payload)`
ancillary chunks describing how it arrived. Drop those and this happens: open a
4-bit indexed sprite carrying grAb, pHYs and sBIT, save it here, reopen it,
export a PNG, and out comes a file with synthesised chunk order and no
ancillary chunks at all. Nothing on screen shows it. That is why the primary
test of this module is a corpus round-trip *through* the format rather than a
fixture, and why ancillary payloads get real container members instead of being
squeezed into JSON. The order may hold an `"IDAT"` entry marking where the
image data sat, when chunks followed it; an older reader skips the entry and
writes those chunks ahead of the image data instead.

Indexed `bKGD` and `hIST` refer to the original palette, not the editable one.
Keep that palette and its recorded reorder with the source so PNG export can
check them against the palette it writes. Older archives without this evidence
still open, but PNG export cannot safely reuse their palette-dependent chunks.

**The manifest is the authority on order, never a directory listing.** Layers
and ancillary chunks both name their member explicitly, so nothing here parses
a filename. `png_doc._rebuild_slots` walks recorded chunk order and ancillary
payloads *in step*, so a read that returned them shuffled would silently
reorder a file's chunks rather than fail.

**Only a document with layer groups needs format version 2.** Its manifest has
a `groups` list of records with `id`, `name`, `parent`, `visible`, `locked`,
`opacity`, `blend_mode` and `collapsed`. IDs are local integers `0..n-1` in
group tuple order on save. `parent` is a group ID or null, and a layer's
optional `group` names its immediate group. `"pass-through"` is distinct from
the `"normal"` blend mode. Groups add no zip members. Version 1 readers must
refuse version 2 rather than silently lose groups and change the picture;
unknown fields that do not require such a refusal can still be added to v1.

**Member timestamps are fixed rather than current**, so saving an unchanged
document twice produces identical bytes. A file that rewrites itself on every
save for no reason is a small version of the behaviour this program exists to
avoid.

What deliberately does not persist: undo history (a loaded document is clean by
construction), the compositor's `revision` fingerprints, and the active group
(unlike collapse state and the active layer index). Layer and group uids are
minted fresh on load to avoid collisions with live objects.
"""

from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np

from daubed.core.color_profile import (
    ColorProfile,
    load_warning,
    parse_iccp,
    profile_from_png_chunks,
)
from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup, check_tree
from daubed.core.palette import LUT_SIZE, Palette
from daubed.core.resolution import PHYS_CHUNK_TYPE, Resolution, ResolutionUnit
from daubed.core.selection import Selection, unpack_mask
from daubed.io.ext_chunks import parse_phys
from daubed.io.png_codec import PngImage, decode, encode
from daubed.io.zip_container import (
    MIMETYPE_MEMBER,
    read_mimetype,
    write_member,
    writing_zip,
)

#: The extension, and what the program calls a file carrying it.
EXTENSION = ".daub"
FORMAT_NAME = "daubED document"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: First member, stored uncompressed, so the format is identifiable from a
#: fixed offset without unzipping anything. Borrowed from OpenRaster, and now
#: written by the container module both formats share.
MIMETYPE = "application/x-daubed-document"
MANIFEST_MEMBER = "manifest.json"

#: Newest readable version; only grouped documents write it.
FORMAT_VERSION = 2


class DaubError(Exception):
    """A `.daub` file that cannot be read as one."""


# ----------------------------------------------------------------------
# Palette <-> JSON
# ----------------------------------------------------------------------


def _palette_to_json(palette: Palette | None) -> dict | None:
    """A palette as plain JSON: entries as `[r,g,b,a]` rows, readable and
    diffable at 256 entries or fewer.

    `trns_length` travels as its own field and is never re-derived from the
    entries. Deriving it by trimming trailing opaque values rewrites the
    common 256-byte tRNS (one zero, the rest opaque) down to a 1-byte one, a
    rewrite of a file nobody asked to change.
    """
    if palette is None:
        return None
    return {
        "entries": palette.entries.tolist(),
        "trns_length": palette.trns_length,
    }


def _palette_from_json(data: object) -> Palette | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise DaubError("manifest palette is not an object")
    entries = np.asarray(data.get("entries"), dtype=np.uint8)
    if entries.ndim != 2 or entries.shape[1] != 4:
        raise DaubError(
            f"manifest palette entries must be (N,4), got {entries.shape}"
        )
    return Palette(entries=entries, trns_length=data.get("trns_length"))


def _source_palette_from_json(data: object) -> Palette | None:
    """Read optional provenance without letting NumPy coerce invalid bytes."""
    if not isinstance(data, dict):
        return None
    entries = data.get("entries")
    if not isinstance(entries, list) or not 1 <= len(entries) <= LUT_SIZE:
        return None
    if any(
        not isinstance(row, list)
        or len(row) != 4
        or any(type(c) is not int or not 0 <= c <= 255 for c in row)
        for row in entries
    ):
        return None
    trns_length = data.get("trns_length")
    if trns_length is not None and (
        type(trns_length) is not int or not 0 <= trns_length <= len(entries)
    ):
        return None
    return _palette_from_json(data)


def _palette_order_from_json(
    data: object, original: Palette | None
) -> tuple[int, ...] | None:
    """Read a new-to-original permutation, not proof it still matches."""
    if original is None or not isinstance(data, list) or len(data) != len(original):
        return None
    if any(type(i) is not int for i in data) or sorted(data) != list(range(len(data))):
        return None
    return tuple(data)


def _renumbered_from_json(
    data: object, original: Palette | None, palette: Palette | None
) -> bool:
    """`Document.indices_renumbered_since_load`, assumed true for a file that
    predates the key and whose palette no longer matches the loaded one: its
    history is unknown, and a wrong False keeps a bKGD naming the wrong colour
    where a wrong True only drops it, the rule such a file was written under."""
    if isinstance(data, bool):
        return data
    return original is not None and palette != original


# ----------------------------------------------------------------------
# Layer pixels <-> PNG members
# ----------------------------------------------------------------------


def _encode_layer(doc: Document, layer: Layer) -> bytes:
    """One layer's pixels as a standalone PNG member.

    **No ancillary chunks and no grAb.** Those are document-level, and they
    live once, in the manifest and the ancillary members. Storing them per
    layer as well would create two sources of truth that can disagree, and only
    one of them would be the one the export path reads.

    `chunk_order` is set explicitly rather than left empty. The encoder emits
    chunks by walking that list, so an indexed image with an empty one comes
    out with no PLTE at all: a file nothing can open, `palette=` being set
    notwithstanding.
    """
    if doc.kind is PixelKind.INDEX8:
        assert doc.palette is not None  # guaranteed by Document.validate()
        # The document's save depth, which validate() already guarantees covers
        # every layer's largest index. PLTE and tRNS are written so a member
        # opens correctly in an ordinary image viewer; the reader ignores both
        # and takes the palette from the manifest, which is the one copy.
        trns = doc.palette.to_alpha_bytes()
        order = ["PLTE"] + (["tRNS"] if trns is not None else [])
        img = PngImage(
            width=doc.size.w,
            height=doc.size.h,
            bit_depth=doc.save_bit_depth,
            color_type=3,
            pixels=layer.pixels,
            palette=doc.palette.to_rgb_bytes(),
            trns=trns,
            ancillary=[],
            chunk_order=order,
        )
    else:
        # **Colour type 6 always, never `choose_color_type`.** That function
        # narrows an alpha-free buffer to type 2, and a layer's alpha is the
        # whole of what makes it a layer rather than a picture: narrowing an
        # opaque-looking one would silently bring it back opaque.
        img = PngImage(
            width=doc.size.w,
            height=doc.size.h,
            bit_depth=8,
            color_type=6,
            pixels=layer.pixels,
            palette=None,
            trns=None,
            ancillary=[],
            chunk_order=[],
        )
    return encode(img)


def _decode_layer(data: bytes, kind: PixelKind) -> np.ndarray:
    """A layer member's pixels, shaped for `kind`.

    Indices come back as uint8 whatever depth they were stored at, and every
    buffer is made C-contiguous before it reaches `Layer`: `_validate_pixels`
    checks dtype and shape but not contiguity, so a view would be accepted here
    and go wrong somewhere else entirely.
    """
    img = decode(data)
    if kind is PixelKind.INDEX8:
        if img.color_type != 3:
            raise DaubError(
                f"indexed document has a layer stored as colour type "
                f"{img.color_type}, expected 3 (indexed)"
            )
        return np.ascontiguousarray(img.pixels, dtype=np.uint8)
    if img.color_type != 6:
        raise DaubError(
            f"truecolour document has a layer stored as colour type "
            f"{img.color_type}, expected 6 (RGBA)"
        )
    return np.ascontiguousarray(img.pixels, dtype=np.uint8)


# ----------------------------------------------------------------------
# Document -> .daub
# ----------------------------------------------------------------------


def _describe_daub(doc: Document) -> tuple[dict, dict[str, Callable[[], bytes]]]:
    """Build the manifest first, deferring member bytes until they are written."""
    doc.sync_save_bit_depth()
    doc.validate()

    members: dict[str, Callable[[], bytes]] = {}
    layers: list[dict] = []
    group_ids = {group.uid: i for i, group in enumerate(doc.layer_groups)}
    former_indices = doc.former_indices or {}
    for i, layer in enumerate(doc.layers):
        member = f"layers/{i:03d}.png"
        members[member] = partial(_encode_layer, doc, layer)
        # Bound positionally through the manifest, not by uid: uids are minted
        # fresh on load (see the module docstring), so a persisted one would
        # name nothing. A raw blob rather than a PNG, matching
        # `selection/mask.bin` and the ancillary payloads.
        former_member = None
        remembered = former_indices.get(layer.uid)
        if remembered is not None:
            former_member = f"former/{i:03d}.bin"
            members[former_member] = remembered.tobytes
        layers.append(
            {
                "member": member,
                # Additive and `.get`-defaulted, so a v1 file without it still
                # loads. Without it, open-indexed-as-truecolour, save here,
                # reopen and export would renumber again, which is the
                # understating direction this format exists to rule out.
                "former_indices_member": former_member,
                "name": layer.name,
                "visible": layer.visible,
                "locked": layer.locked,
                "opacity": layer.opacity,
                # The enum's value string, which the Layers panel already
                # treats as a stable vocabulary by deriving its labels from it.
                "blend_mode": layer.blend_mode.value,
                # Additive, per this format's own docstring: an older reader
                # ignores a key it does not know, so this needs no version
                # bump. Absent (None) for every non-animated layer.
                "frame": (
                    None
                    if layer.frame is None
                    else {"delay_ms": layer.frame.delay_ms}
                ),
            }
        )
        if layer.group_uid is not None:
            layers[-1]["group"] = group_ids[layer.group_uid]

    manifest: dict = {
        "format_version": FORMAT_VERSION if group_ids else 1,
        "size": {"w": doc.size.w, "h": doc.size.h},
        "kind": doc.kind.value,
        "save_bit_depth": doc.save_bit_depth,
        "active_index": doc.active_index,
        "layers": layers,
        "palette": _palette_to_json(doc.palette),
        "offsets": (
            None if doc.offsets is None else {"x": doc.offsets.x, "y": doc.offsets.y}
        ),
        "former_palette": _palette_to_json(doc.former_palette),
        "former_save_bit_depth": doc.former_save_bit_depth,
        # Travels with the pair above for the same reason: it was worked out
        # while the document was still indexed, and cannot be worked out again
        # from a truecolour one. Dropped, a save-and-reopen would convert back
        # silently where a live document would have said what it cost.
        "former_renumbering_warning": doc.former_renumbering_warning,
        # Additive for the same reason "frame" is on each layer entry above:
        # without it, an animation saved here and reopened would come back
        # with `loop_count=None`, silently turning a looping or single-play
        # animation into one that plays exactly once (the load path's
        # default), which is the loss this format exists to prevent.
        "loop_count": doc.loop_count,
        # Additive and `.get`-defaulted for the same reason "loop_count" is:
        # a GIF's logical-screen background index is a stored value the file
        # names, so dropping it here would make a .daub round trip rewrite it.
        "background_index": doc.background_index,
        # Additive and `.get`-defaulted like "loop_count". Kept so that a GIF
        # animation to .daub to GIF or APNG still says the GIF's disposal is lost.
        "from_animated_gif": doc.from_animated_gif,
        # The same, for an animated WebP, which keeps no `source` either.
        "from_animated_webp": doc.from_animated_webp,
        # Numerator/denominator pairs rather than a float, for the same
        # exactness reason the field itself uses `Fraction`: a float would
        # turn 3780 pixels per metre into 96.012 dpi and back into a rounding
        # gamble. Additive and `.get`-defaulted, so no FORMAT_VERSION bump.
        "resolution": (
            None
            if doc.resolution is None
            else {
                "x": [doc.resolution.x.numerator, doc.resolution.x.denominator],
                "y": [doc.resolution.y.numerator, doc.resolution.y.denominator],
                "unit": doc.resolution.unit.value,
            }
        ),
        # **Persisted despite its own docstring calling it session state.**
        # Together with `former_palette` it means "this is a truecolour view of
        # an indexed file, and an export should put it back in its palette".
        # Drop it and the sequence open-indexed-as-truecolour, save here,
        # reopen, export writes RGBA where a direct PNG round-trip would have
        # written indexed, a format change nobody asked for.
        "restore_indexed_on_save": doc.restore_indexed_on_save,
        # Additive and `.get`-defaulted like "loop_count". Kept so that
        # icon to .daub to icon still names the sizes an icon save leaves out.
        "other_icon_sizes": (
            None
            if doc.other_icon_sizes is None
            else [[w, h] for w, h in doc.other_icon_sizes]
        ),
    }

    if group_ids:
        manifest["groups"] = [
            {
                "id": group_ids[group.uid],
                "name": group.name,
                "parent": None if group.parent is None else group_ids[group.parent],
                "visible": group.visible,
                "locked": group.locked,
                "opacity": group.opacity,
                "blend_mode": (
                    "pass-through" if group.blend_mode is None else group.blend_mode.value
                ),
                "collapsed": group.uid in doc.collapsed_groups,
            }
            for group in doc.layer_groups
        ]

    if doc.source is None:
        # **Stays null rather than becoming a default SourceInfo.**
        # `choose_color_type` has a distinct no-provenance branch: it picks
        # the narrowest type the content needs, where a recorded type 6 would
        # pin RGBA unconditionally. Synthesising provenance a document never
        # had would make a New document export as RGBA where it should be RGB.
        manifest["source"] = None
    else:
        ancillary = []
        for i, (name, payload) in enumerate(doc.source.ancillary):
            member = f"source/ancillary/{i:03d}.bin"
            members[member] = lambda payload=payload: payload
            ancillary.append({"name": name, "member": member})
        manifest["source"] = {
            "color_type": doc.source.color_type,
            "bit_depth": doc.source.bit_depth,
            "chunk_order": list(doc.source.chunk_order),
            "ancillary": ancillary,
            "normalized": doc.source.normalized,
            "path": doc.source.path,
        }
        if doc.source.loaded_palette is not None:
            manifest["source"]["loaded_palette"] = _palette_to_json(
                doc.source.loaded_palette
            )
            if doc.palette_order_since_load is not None:
                manifest["source"]["palette_order_since_load"] = list(
                    doc.palette_order_since_load
                )
            # Always written beside a loaded palette, False included, so a
            # file that predates the key reads as such (`_renumbered_from_json`).
            manifest["source"]["indices_renumbered_since_load"] = (
                doc.indices_renumbered_since_load
            )
    if doc.source is None or doc.source.loaded_palette is None:
        # Top level where there is no loaded palette to sit beside: a GIF load
        # keeps no `source`, yet its background index still needs the flag.
        manifest["indices_renumbered_since_load"] = doc.indices_renumbered_since_load

    # Additive and `.get`-defaulted: a reader that predates it ignores it, and
    # a file that predates it falls back to its own colour chunks on read.
    # Always written, untagged included, so this reader can tell the two apart.
    manifest["color_profile"], profile_members = _color_profile_to_json(
        doc.color_profile
    )
    members.update(profile_members)

    selection = doc.selection
    if selection is None:
        manifest["selection"] = None
    else:
        bounds = selection.bounds
        entry: dict = {
            "bounds": {"x": bounds.x, "y": bounds.y, "w": bounds.w, "h": bounds.h},
            "mask": None,
        }
        if selection.packed is not None:
            # Flat, and deliberately not the row-wise packing a Selection
            # holds in memory: the two differ whenever the width is not a
            # multiple of eight, and this is a shipped format version whose
            # existing readers already unpack flat. `packbits` pads to a byte
            # boundary and forgets the shape, so the manifest carries it back.
            packed = selection.packed
            members["selection/mask.bin"] = lambda: np.packbits(
                unpack_mask(packed, bounds.w)
            ).tobytes()
            entry["mask"] = {
                "member": "selection/mask.bin",
                "h": bounds.h,
                "w": bounds.w,
            }
        if selection.coverage is not None:
            # Additive and `.get`-defaulted, so no FORMAT_VERSION bump. An older
            # daubED ignores it and opens the 50% shape `mask` above describes.
            members["selection/coverage.bin"] = selection.coverage.tobytes
            # Raw uint8, row-major over `bounds`.
            entry["coverage"] = {"member": "selection/coverage.bin"}
        manifest["selection"] = entry

    return manifest, members


def document_to_daub(doc: Document) -> tuple[dict, dict[str, bytes]]:
    """Materialize the manifest and members for inspection without a file."""
    manifest, members = _describe_daub(doc)
    return manifest, {name: build() for name, build in members.items()}


def _read_member(members, name: str, what: str) -> bytes:
    try:
        return members(name)
    except KeyError:
        raise DaubError(f"{what} names a member {name!r} that is not in the file")


# ----------------------------------------------------------------------
# .daub -> Document
# ----------------------------------------------------------------------


def _node_fields_from_json(fields: dict, what: str, *, group: bool = False) -> dict:
    """Read v2 layer or group scalars without coercing JSON values."""
    if not isinstance(fields.get("name"), str):
        raise DaubError(f"{what} name must be a string")
    for flag in ("visible", "locked", "collapsed") if group else ("visible", "locked"):
        if type(fields.get(flag)) is not bool:
            raise DaubError(f"{what} {flag} must be a boolean")
    opacity = fields.get("opacity")
    # A range check rejects NaN and infinities, without converting huge ints.
    if type(opacity) not in (int, float) or not 0 <= opacity <= 1:
        raise DaubError(f"{what} opacity must be a number in 0..1")
    blend = fields.get("blend_mode")
    try:
        mode = None if group and blend == "pass-through" else BlendMode(blend)
    except ValueError as exc:
        raise DaubError(f"{what} has an invalid blend mode: {blend!r}") from exc
    return dict(
        name=fields["name"], visible=fields["visible"], locked=fields["locked"],
        opacity=float(opacity), blend_mode=mode,
    )


def _layer_from_json(
    entry: dict, pixels: np.ndarray, *, group_uid: int | None = None,
    strict: bool = False,
) -> Layer:
    fields = dict(
        name=entry.get("name", "Layer"),
        visible=entry.get("visible", True),
        locked=entry.get("locked", False),
        opacity=entry.get("opacity", 1.0),
        blend_mode=entry.get("blend_mode", BlendMode.NORMAL.value),
    )
    if strict:
        fields = _node_fields_from_json(fields, "layer")
    else:
        fields.update(
            visible=bool(fields["visible"]), locked=bool(fields["locked"]),
            opacity=float(fields["opacity"]), blend_mode=BlendMode(fields["blend_mode"]),
        )
    frame = entry.get("frame")
    return Layer(
        pixels=pixels, **fields, group_uid=group_uid,
        frame=None if frame is None else FrameInfo(delay_ms=int(frame["delay_ms"])),
    )


def _v2_tree_from_json(
    group_entries: object, layer_entries: object, kind: PixelKind,
) -> tuple[tuple[LayerGroup, ...], frozenset[int], list[Layer]]:
    """Resolve local IDs and validate the tree using layers with no pixel data."""
    if not isinstance(group_entries, list) or not group_entries:
        raise DaubError("format version 2 requires a non-empty groups list")
    if not isinstance(layer_entries, list):
        raise DaubError("manifest layers must be a list")

    uids: dict[int, int] = {}
    for entry in group_entries:
        if not isinstance(entry, dict):
            raise DaubError("manifest group entry must be an object")
        local_id = entry.get("id")
        if type(local_id) is not int or not 0 <= local_id < len(group_entries):
            raise DaubError("manifest group id must be an integer in 0..n-1")
        if local_id in uids:
            raise DaubError(f"duplicate manifest group id {local_id}")
        uids[local_id] = next_uid()

    def resolve(local_id: object, what: str) -> int:
        if type(local_id) is not int:
            raise DaubError(f"{what} must be an integer group id")
        if local_id not in uids:
            raise DaubError(f"{what} refers to unknown group id {local_id}")
        return uids[local_id]

    groups = []
    collapsed = set()
    for entry in group_entries:
        local_id = entry["id"]
        what = f"manifest group {local_id}"
        fields = _node_fields_from_json(entry, what, group=True)
        if "parent" not in entry:
            raise DaubError(f"{what} has no parent field")
        parent = entry["parent"]
        uid = uids[local_id]
        groups.append(LayerGroup(
            uid=uid, parent=None if parent is None else resolve(parent, f"{what} parent"),
            **fields,
        ))
        if entry["collapsed"]:
            collapsed.add(uid)

    # Share one empty array. Layer.replacement installs decoded pixels later,
    # without changing the freshly minted uid or revision zero.
    empty = np.empty((0, 0), dtype=np.uint8)
    headers = []
    for i, entry in enumerate(layer_entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("member"), str):
            raise DaubError(f"manifest layer {i + 1} must name a member")
        group_uid = resolve(entry["group"], f"layer {i + 1} group") if "group" in entry else None
        try:
            layer = _layer_from_json(entry, empty, group_uid=group_uid, strict=True)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise DaubError(f"manifest layer {i + 1} is malformed: {exc}") from exc
        if kind is PixelKind.INDEX8 and not (
            layer.opacity == 1.0 and layer.blend_mode is BlendMode.NORMAL
        ):
            raise DaubError(f"indexed layer {layer.name!r} must be Normal at opacity 1")
        headers.append(layer)

    try:
        check_tree(headers, groups, kind)
    except ValueError as exc:
        raise DaubError(str(exc)) from exc
    return tuple(groups), frozenset(collapsed), headers


def document_from_daub(manifest: dict, members, path: str | None = None) -> Document:
    """Rebuild a document from a manifest and a member reader.

    `members` is called with a member name and returns its bytes, raising
    `KeyError` if it is absent, a plain function rather than a mapping so a
    reader can pull members out of an open archive one at a time instead of
    holding a whole multi-layer document's worth of blobs in memory twice.
    """
    if not isinstance(manifest, dict):
        raise DaubError("manifest must be an object")
    version = manifest.get("format_version")
    if type(version) is not int:
        raise DaubError("manifest has no format_version")
    if version > FORMAT_VERSION:
        # **Refused outright rather than read partially.** A partial read of a
        # newer file looks like a successful open of a document that has quietly
        # lost whatever the newer version added, and saving it back would then
        # write that loss to disk.
        raise DaubError(
            f"this file is format version {version}, and this build of daubED "
            f"reads up to version {FORMAT_VERSION}. A newer version of the "
            "program is needed to open it."
        )

    try:
        kind = PixelKind(manifest["kind"])
        size = Size(int(manifest["size"]["w"]), int(manifest["size"]["h"]))
        layer_entries = manifest["layers"]
    except (KeyError, TypeError, ValueError) as exc:
        raise DaubError(f"manifest is missing or malformed: {exc}")

    if not layer_entries:
        raise DaubError("manifest lists no layers")

    groups = ()
    collapsed = frozenset()
    headers = None
    if version == 2:
        groups, collapsed, headers = _v2_tree_from_json(
            manifest.get("groups"), layer_entries, kind
        )

    layers = []
    former_blobs: list[bytes | None] = []
    for i, entry in enumerate(layer_entries):
        data = _read_member(members, entry["member"], "a layer")
        former_member = entry.get("former_indices_member")
        former_blobs.append(
            None
            if former_member is None
            else _read_member(members, former_member, "remembered indices")
        )
        pixels = _decode_layer(data, kind)
        layers.append(
            _layer_from_json(entry, pixels) if headers is None
            else headers[i].replacement(pixels, keep_uid=True)
        )

    offsets = manifest.get("offsets")
    source_entry = manifest.get("source")
    source = None
    palette_order = None
    # Overwritten below by the in-source flag or its fallback. A file that
    # predates the top-level key has no evidence of an edit, so reads False.
    renumbered = manifest.get("indices_renumbered_since_load") is True
    palette = _palette_from_json(manifest.get("palette"))
    former_palette = _palette_from_json(manifest.get("former_palette"))
    if source_entry is not None:
        ancillary = tuple(
            (a["name"], _read_member(members, a["member"], "an ancillary chunk"))
            for a in source_entry.get("ancillary", ())
        )
        loaded_palette = _source_palette_from_json(source_entry.get("loaded_palette"))
        source = SourceInfo(
            color_type=source_entry["color_type"],
            bit_depth=source_entry["bit_depth"],
            chunk_order=tuple(source_entry.get("chunk_order", ())),
            ancillary=ancillary,
            normalized=bool(source_entry.get("normalized", False)),
            # The file's own location, not where it once came from: a document
            # reopened after a move should not claim a path that no longer
            # holds it.
            path=path,
            loaded_palette=loaded_palette,
        )
        palette_order = _palette_order_from_json(
            source_entry.get("palette_order_since_load"), loaded_palette
        )
        in_source = source_entry.get("indices_renumbered_since_load")
        if loaded_palette is not None or isinstance(in_source, bool):
            renumbered = _renumbered_from_json(
                in_source,
                loaded_palette,
                palette if palette is not None else former_palette,
            )

    color_profile, profile_warnings = _color_profile_from_json(
        manifest.get("color_profile"), members, source
    )

    doc = Document(
        size=size,
        kind=kind,
        layers=layers,
        palette=palette,
        save_bit_depth=int(manifest.get("save_bit_depth", 8)),
        active_index=int(manifest.get("active_index", 0)),
        offsets=None if offsets is None else Point(offsets["x"], offsets["y"]),
        selection=_selection_from_json(manifest.get("selection"), members),
        source=source,
        palette_order_since_load=palette_order,
        indices_renumbered_since_load=renumbered,
        former_palette=former_palette,
        former_save_bit_depth=manifest.get("former_save_bit_depth"),
        former_renumbering_warning=manifest.get("former_renumbering_warning"),
        former_indices=_former_indices_from_blobs(layers, former_blobs),
        restore_indexed_on_save=bool(manifest.get("restore_indexed_on_save", False)),
        loop_count=manifest.get("loop_count"),
        background_index=manifest.get("background_index"),
        from_animated_gif=bool(manifest.get("from_animated_gif", False)),
        from_animated_webp=bool(manifest.get("from_animated_webp", False)),
        other_icon_sizes=_icon_sizes_from_json(manifest.get("other_icon_sizes")),
        resolution=_resolution_from_json(manifest.get("resolution"), source),
        color_profile=color_profile,
        warnings=profile_warnings,
        layer_groups=groups,
        collapsed_groups=collapsed,
    )
    doc.validate()
    return doc


def _former_indices_from_blobs(
    layers: list[Layer], blobs: list[bytes | None]
) -> dict[int, np.ndarray] | None:
    """Rebuild the remembered indices against the uids minted on this load.

    The byte length is checked against the layer's own decoded size rather
    than trusted, so a hand-edited archive raises instead of reshaping
    whatever happens to be there into a plausible-looking picture.
    """
    rebuilt: dict[int, np.ndarray] = {}
    for layer, blob in zip(layers, blobs):
        if blob is None:
            continue
        h, w = layer.pixels.shape[:2]
        if len(blob) != h * w:
            raise DaubError(
                f"remembered indices for layer '{layer.name}' are "
                f"{len(blob)} bytes, but the layer is {w}x{h} ({h * w})"
            )
        remembered = np.frombuffer(blob, dtype=np.uint8).reshape(h, w)
        remembered.flags.writeable = False
        rebuilt[layer.uid] = remembered
    return rebuilt or None


def _icon_sizes_from_json(entry: object) -> tuple[tuple[int, int], ...] | None:
    """The stored `[w, h]` pairs as the tuple `Document` holds, or None."""
    if not entry:
        return None
    return tuple((int(w), int(h)) for w, h in entry)


def _resolution_from_json(entry: object, source: SourceInfo | None) -> Resolution | None:
    """The stored pair, or the one parsed back out of a pre-`resolution`
    file's own `pHYs` chunk.

    **The fallback is the leg that stops silent data loss.** A `.daub` written
    before this key existed carries `pHYs` verbatim in its persisted source but
    has no `resolution`. Loaded as `None`, the very next PNG export would run
    the save path's chunk-agreement step against an empty field and *delete*
    the chunk. Re-parsing it here is lossless, because the payload is right
    there.
    """
    if entry is None:
        if source is None:
            return None
        for name, payload in source.ancillary:
            if name == PHYS_CHUNK_TYPE:
                try:
                    return parse_phys(payload)
                except ValueError:
                    return None
        return None
    if not isinstance(entry, dict):
        raise DaubError(f"manifest resolution must be an object, got {type(entry)}")
    try:
        x = Fraction(int(entry["x"][0]), int(entry["x"][1]))
        y = Fraction(int(entry["y"][0]), int(entry["y"][1]))
        unit = ResolutionUnit(entry["unit"])
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise DaubError(f"manifest resolution is malformed: {exc}")
    return Resolution(x=x, y=y, unit=unit)


#: Where a profile's byte payloads live in the container.
ICCP_MEMBER = "color_profile/iccp.bin"
ICC_MEMBER = "color_profile/icc.bin"


def _color_profile_to_json(
    profile: ColorProfile | None,
) -> tuple[dict, dict[str, Callable[[], bytes]]]:
    """The manifest's `color_profile` entry and the members it names.

    **Untagged is written as `{"untagged": true}`, never as null or an absent
    key.** Absent means a file from before the key, whose colour chunks in
    `source/ancillary` are re-parsed on read; an explicit untagged has to
    beat any chunk still sitting there, or a profile removed in the session
    would come back on reopen.

    The `iCCP` payload is stored verbatim, so a malformed one survives, and
    the ICC bytes and name it yields are derived from it again on read rather
    than stored twice (members are stored uncompressed). Only an ICC profile
    the payload does not yield, such as one from a JPEG, gets its own member.
    """
    if profile is None:
        return {"untagged": True}, {}
    members: dict[str, Callable[[], bytes]] = {}
    entry: dict = {
        "srgb_intent": profile.srgb_intent,
        "gamma": profile.gamma,
        "chrm": None if profile.chrm is None else profile.chrm.hex(),
    }
    derived_name, derived_icc = (None, None)
    if profile.iccp_payload is not None:
        payload = profile.iccp_payload
        members[ICCP_MEMBER] = lambda: payload
        entry["iccp"] = {"member": ICCP_MEMBER}
        derived_name, derived_icc = parse_iccp(payload)
    if profile.icc is not None and profile.icc != derived_icc:
        icc = profile.icc
        members[ICC_MEMBER] = lambda: icc
        entry["icc"] = {"member": ICC_MEMBER}
    if profile.icc_name != derived_name:
        entry["icc_name"] = profile.icc_name
    return entry, members


def _color_profile_from_json(
    entry: object, members, source: SourceInfo | None
) -> tuple[ColorProfile | None, list[str]]:
    """The stored profile and its load warning, or, for a file written before
    the key existed, the one its own colour chunks state.

    The fallback is `_resolution_from_json`'s, for the same reason: a pre-key
    file carries its chunks verbatim in `source/ancillary`, so re-parsing them
    is lossless, and loading it untagged would let the save path, which
    treats the field as the authority, drop them on the next PNG export.
    """
    if entry is None:
        if source is None:
            return None, []
        return profile_from_png_chunks(
            source.ancillary, greyscale=source.color_type in (0, 4)
        )
    if not isinstance(entry, dict):
        raise DaubError(f"manifest color_profile must be an object, got {type(entry)}")
    if entry.get("untagged") is True:
        return None, []
    try:
        iccp_payload = icc = icc_name = None
        if entry.get("iccp") is not None:
            iccp_payload = _read_member(
                members, entry["iccp"]["member"], "a colour profile"
            )
            icc_name, icc = parse_iccp(iccp_payload)
        if entry.get("icc") is not None:
            icc = _read_member(members, entry["icc"]["member"], "a colour profile")
        if "icc_name" in entry:
            icc_name = entry["icc_name"]
        chrm = entry.get("chrm")
        profile = ColorProfile(
            icc=icc,
            icc_name=_optional(icc_name, str),
            iccp_payload=iccp_payload,
            srgb_intent=_optional(entry.get("srgb_intent"), int),
            gamma=_optional(entry.get("gamma"), int),
            chrm=None if chrm is None else bytes.fromhex(chrm),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DaubError(f"manifest color_profile is malformed: {exc}") from exc
    if profile == ColorProfile():
        raise DaubError("manifest color_profile states nothing and is not untagged")
    warning = load_warning(profile)
    return profile, [] if warning is None else [warning]


def _optional(value: object, kind: type):
    if value is not None and type(value) is not kind:
        raise TypeError(f"expected {kind.__name__} or null, got {value!r}")
    return value


def _selection_from_json(entry: object, members) -> Selection | None:
    """Rebuild a selection through `from_rect`/`from_mask`/`from_coverage`,
    never the bare constructor.

    `from_mask` normalises an all-True mask back to a bare rectangle and trims
    the bounds to what the mask actually covers. A reader that skipped that would
    produce a selection the model itself would never have built: one that
    compares equal to the free rectangular version of itself while still
    charging the 512 MiB history budget for a raster.
    """
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise DaubError("manifest selection is not an object")
    b = entry["bounds"]
    bounds = Rect(int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"]))
    coverage_entry = entry.get("coverage")
    if coverage_entry is not None:
        # Authoritative over `mask`, which is only its 50% shape kept for
        # older readers; `from_coverage` rebuilds that shape itself.
        blob = _read_member(members, coverage_entry["member"], "a selection coverage")
        if len(blob) != bounds.h * bounds.w:
            raise DaubError(
                f"selection coverage member holds {len(blob)} bytes, needs "
                f"{bounds.h * bounds.w}"
            )
        coverage = np.frombuffer(blob, dtype=np.uint8).reshape(bounds.h, bounds.w)
        return Selection.from_coverage(bounds, coverage)
    mask_entry = entry.get("mask")
    if mask_entry is None:
        return Selection.from_rect(bounds)

    h, w = int(mask_entry["h"]), int(mask_entry["w"])
    packed = _read_member(members, mask_entry["member"], "a selection mask")
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
    if bits.size < h * w:
        raise DaubError(
            f"selection mask member holds {bits.size} bits, needs {h * w}"
        )
    # Sliced before the reshape: packbits pads the tail out to a byte boundary.
    mask = bits[: h * w].reshape(h, w).astype(bool)
    return Selection.from_mask(bounds, mask)


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def losses(doc: Document) -> tuple[str, ...]:
    """Nothing: this is the format the document model was serialised from.

    Part of the four-member codec contract (`load`, `save`, `FORMAT_NAME`,
    `losses`). The native format is the one place an empty answer needs no
    qualification at all: if anything were missing here it would be a defect
    in this module rather than a property of the container.
    """
    return ()


def refusal(doc: Document) -> str | None:
    """None: the native format writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a `.daub` file, atomically.

    The container preamble (atomic write, mimetype member first and stored)
    is `io/zip_container.py`'s, shared with OpenRaster.
    """
    manifest, members = _describe_daub(doc)
    with writing_zip(path, MIMETYPE) as zf:
        write_member(zf, MANIFEST_MEMBER, json.dumps(manifest, indent=1).encode())
        for name in sorted(members):
            write_member(zf, name, members[name]())


def load(path: str | os.PathLike) -> Document:
    """Read a `.daub` file into an editable Document."""
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as zf:
            mimetype = read_mimetype(zf)
            if mimetype is None:
                raise DaubError(
                    f"this zip archive is not a {FORMAT_NAME}: it has no "
                    f"{MIMETYPE_MEMBER} member"
                )
            if mimetype != MIMETYPE:
                raise DaubError(
                    f"this file declares itself as {mimetype!r}, not a {FORMAT_NAME}"
                )
            try:
                manifest = json.loads(zf.read(MANIFEST_MEMBER))
            except KeyError:
                raise DaubError(f"no {MANIFEST_MEMBER} in the file")
            except (ValueError, RecursionError) as exc:
                raise DaubError(f"{MANIFEST_MEMBER} is not valid JSON: {exc}")
            return document_from_daub(manifest, zf.read, path=str(path))
    except zipfile.BadZipFile as exc:
        raise DaubError(f"not a readable {FORMAT_NAME}: {exc}")
