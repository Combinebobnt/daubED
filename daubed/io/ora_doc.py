"""Document <-> OpenRaster bridge: a layer stack that other editors can open.

The same shape as `daub_doc.py`, a zip of one PNG per layer, with an XML
manifest where the native format has a JSON one. `io/zip_container.py` holds
the part that is genuinely identical: the atomic write, the fixed member
timestamps, and the uncompressed `mimetype` member that has to come first. The
layer encoding is deliberately *not* shared, for the reason below.

**Every OpenRaster layer is an RGBA PNG: the format has no indexed mode at
all.** That is the one thing to know about this codec. Saving an indexed
document here expands it through `core.convert.to_rgba`, which is exact in
colour, so no pixel changes; what is lost is the *index identity*, the thing
this program treats as authoritative. `losses()` says so on every such save.
Loading is the same fact from the other side: an OpenRaster file always opens
as a truecolour document, and this codec never tries to detect an on-palette
image and quantise it back. Real Doom palettes hold
byte-identical duplicate entries, and the transparent index (usually 247, which
repeats the black at index 0) can duplicate an opaque colour, so a proximity-based
requantisation punches holes in a sprite by colour alone.

That puts OpenRaster in `AGENTS.md`'s import/export tier rather than the
corpus round-trip one, despite it being the only non-native format here that
keeps a layer stack at all. What it is *for* is interop: GIMP and Krita both
read and write it, and it is unencumbered, so it is the way a layered document
leaves this program without becoming a flat picture.

**Layer order in `stack.xml` is topmost first**, the reverse of the
bottom-first order this program's model and compositor use. Both directions
reverse, and a test asserts against the XML text rather than against a round
trip: a save and load that reversed consistently wrong would agree with each
other forever and look right on any single-layer file.

**Groups follow the OpenRaster 0.0.6 Layer Stack Specification.** The root
stack is implicit and has no attributes; nested stack offsets are ignored.
The default `isolate` applies the stack's opacity and blend to its composite.
`auto` ignores the stack's blend and draws its children against the backdrop,
multiplying its opacity into their own. On import that factor travels through
auto descendants and stops at a layer or an isolated composite. The auto
groups themselves become full-opacity Pass Through, with visibility inherited
through the tree. Beyond the supported depth, the excess groups are folded
into their retained ancestor, multiplying opacity, ANDing visibility and
dropping isolation and group blend.

**A faded daubED Pass Through is not ORA `auto`**: it cross-fades the final
composite against the backdrop instead of fading each child. Export keeps the
editable tree, child settings and group opacity by approximating that group
as isolated Normal. Backdrop-dependent blending may change, so `losses()`
warns, and the merged image and thumbnail reflect the exported stack.

**A layer may be smaller than the canvas and positioned by `x`/`y`.** This
program's layers are all canvas-sized (`core.flatten` checks it), so a loaded
layer is pasted into a transparent full-canvas buffer at its offset and
anything hanging past an edge is cropped, with a warning naming the layer.
Saving always writes full-canvas layers at 0,0.

**`mergedimage.png` is written on every save**, as the spec requires: it is
what a viewer that does not composite shows, and a file without one is
incomplete rather than merely unadorned. `Thumbnails/thumbnail.png` is written
too, nearest-neighbour from the same merged buffer, which costs an array index
and nothing else.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES, profile_loss
from daubed.core.convert import to_rgba
from daubed.core.document import Document
from daubed.core.flatten import flatten_rgba
from daubed.core.frames import is_animation
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, Layer, PixelKind, next_uid
from daubed.core.layer_tree import MAX_GROUP_DEPTH, LayerGroup
from daubed.core.palette import Palette
from daubed.io.apng_codec import ANIMATION_CHUNK_TYPES
from daubed.io.ext_chunks import GRAB_CHUNK_TYPE
from daubed.io.png_codec import PngImage, decode, encode
from daubed.io.zip_container import (
    MIMETYPE_MEMBER,
    read_mimetype,
    write_member,
    writing_zip,
)

#: The extension, and what the program calls a file carrying it. The dialog
#: labels are derived from this rather than written out again, so there is one
#: place a format states its own name.
EXTENSION = ".ora"
FORMAT_NAME = "OpenRaster image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: Exactly what the first member has to contain, per the spec.
MIMETYPE = "image/openraster"
STACK_MEMBER = "stack.xml"
MERGED_MEMBER = "mergedimage.png"
THUMBNAIL_MEMBER = "Thumbnails/thumbnail.png"

#: Keep flat files at their original revision. Isolation needs a newer one.
ORA_VERSION = "0.0.3"
GROUPED_ORA_VERSION = "0.0.6"
THUMBNAIL_MAX = 256

#: `svg:src-over` is OpenRaster's name for what this program calls Normal, and
#: the default when a layer names no blend mode at all. Every other mode's
#: `BlendMode` value already *is* its SVG name, so the table below is derived
#: rather than written out: a thirteenth mode is then mapped the moment it is
#: added, and a test pins the one exception.
NORMAL_OP = "svg:src-over"


class OraError(Exception):
    """An OpenRaster file that cannot be read as one."""


def composite_op(mode: BlendMode) -> str:
    """The `composite-op` attribute for one of this program's blend modes."""
    return NORMAL_OP if mode is BlendMode.NORMAL else f"svg:{mode.value}"


#: The read direction of `composite_op`, built from it so the two cannot drift.
BLEND_MODES = {composite_op(mode): mode for mode in BlendMode}

INDEX_LOST = (
    "OpenRaster has no indexed colour, so this image's palette identity will "
    "not be saved"
)
OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in an OpenRaster "
    "image and will not be saved"
)
METADATA_LOST = (
    "the PNG metadata this image arrived with ({chunks}) has no OpenRaster "
    "equivalent and will not be saved"
)
ANIMATION_LOST = (
    "OpenRaster has no animation, so this image's frames will be saved as "
    "ordinary layers and their frame delays will not be saved"
)
FADED_PASS_THROUGH_LOST = (
    "OpenRaster cannot keep faded Pass Through; affected layer groups will "
    "use isolated Normal at the same opacity, which can change blending"
)
GROUP_LOCKS_LOST = "OpenRaster does not save layer group locks"
GROUP_COLLAPSE_LOST = "OpenRaster does not save which layer groups are collapsed"

UNKNOWN_BLEND_WARNING = (
    "the layer {name!r} is set to the blend mode {op}, which this program "
    "does not have, so it has been opened as Normal"
)
UNKNOWN_GROUP_BLEND_WARNING = (
    "the layer group {name!r} is set to the blend mode {op}, which this "
    "program does not have, so it has been opened as isolated Normal"
)
UNKNOWN_ISOLATION_WARNING = (
    "the layer group {name!r} has unknown isolation {isolation!r}, "
    "so it has been opened as isolated"
)
CROPPED_WARNING = (
    "the layer {name!r} extends past the edge of the image, and the part "
    "outside it has been cropped"
)
GROUPS_FLATTENED_WARNING = (
    f"layer groups nested past level {MAX_GROUP_DEPTH} were folded into their "
    "ancestor: opacity and visibility were applied to their layers, but "
    "isolation and group blend modes were not kept"
)
EMPTY_GROUP_WARNING = "an empty layer group was left out: this program keeps no empty groups"


def _faded_pass_through(group: LayerGroup) -> bool:
    return group.blend_mode is None and group.opacity != 1.0


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to an OpenRaster image would not carry across.

    Part of the four-member contract every codec in this program implements
    (`load`, `save`, `FORMAT_NAME`, `losses`). Mandatory rather than optional
    on purpose: an optional hook lets a codec that never implemented it claim
    losslessness by omission, which is the opposite of what this seam is for.

    Answers from the document alone and never flattens it, since it runs on
    every save. The index sentence also covers a document this program opened
    out of a palette and is holding as truecolour: an ordinary save puts one
    of those back in its own palette, and a save to here cannot.

    **This is the only place a multi-layer save to this format says anything
    at all**, since the window's flatten and animation warnings both stay
    quiet for a format that keeps the stack. So the animation sentence is read
    off the layers' own frame timing rather than off the source chunks alone:
    a document loaded from a GIF carries `FrameInfo` and no `SourceInfo`, and
    a chunk-only test would let its timing go with nothing said anywhere.
    """
    drops: list[str] = []
    if doc.kind is PixelKind.INDEX8 or (
        doc.restore_indexed_on_save and doc.former_palette is not None
    ):
        drops.append(INDEX_LOST)
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)
    animation_chunks = _animation_chunks(doc)
    if animation_chunks or is_animation(doc):
        drops.append(ANIMATION_LOST)
    if doc.source is not None:
        # grAb is excluded because the offsets sentence covers it, the
        # animation chunks because the animation sentence does, and the colour
        # chunks because the profile sentence does. Naming the same loss twice
        # reads as two losses.
        names = sorted(
            {
                name
                for name, _payload in doc.source.ancillary
                if name != GRAB_CHUNK_TYPE
                and name not in animation_chunks
                and name not in COLOR_CHUNK_TYPES
            }
        )
        if names:
            drops.append(METADATA_LOST.format(chunks=", ".join(names)))
    profile = profile_loss(doc.color_profile)
    if profile is not None:
        drops.append(profile)
    if any(_faded_pass_through(group) for group in doc.layer_groups):
        drops.append(FADED_PASS_THROUGH_LOST)
    if any(group.locked for group in doc.layer_groups):
        drops.append(GROUP_LOCKS_LOST)
    if any(group.uid in doc.collapsed_groups for group in doc.layer_groups):
        drops.append(GROUP_COLLAPSE_LOST)
    return tuple(drops)


def _animation_chunks(doc: Document) -> tuple[str, ...]:
    """The animation chunk types `doc`'s source carries, if any."""
    if doc.source is None:
        return ()
    return tuple(
        sorted(
            {
                name
                for name, _payload in doc.source.ancillary
                if name in ANIMATION_CHUNK_TYPES
            }
        )
    )


# ----------------------------------------------------------------------
# Document -> OpenRaster
# ----------------------------------------------------------------------


def layer_member(index: int) -> str:
    """Where layer `index` of the model's own bottom-first stack is stored.

    Numbered by model index rather than by position in `stack.xml`, so a
    member's number is the layer's place in the stack the program shows. The
    manifest is what states the order either way: nothing here or in the
    reader parses a member name.
    """
    return f"data/layer{index:03d}.png"


def _encode_rgba(pixels: np.ndarray) -> bytes:
    """One RGBA buffer as a standalone PNG member.

    **Colour type 6 always, never `choose_color_type`.** That function narrows
    an alpha-free buffer to type 2, and a layer's alpha is the whole of what
    makes it a layer rather than a picture, so narrowing an opaque-looking one
    would silently bring it back opaque. The merged image goes out the same
    way, since a reader compositing it over its own background needs the alpha.
    """
    height, width, _ = pixels.shape
    return encode(
        PngImage(
            width=width,
            height=height,
            bit_depth=8,
            color_type=6,
            pixels=np.ascontiguousarray(pixels),
            palette=None,
            trns=None,
            ancillary=[],
            chunk_order=[],
        )
    )


def _opacity_text(value: float) -> str:
    """A layer opacity as the decimal string the attribute wants.

    `repr` rather than a fixed number of places: it is the shortest string
    that reads back as the same float, so a save and reload does not walk the
    value.
    """
    return repr(float(value))


def _thumbnail(merged: np.ndarray) -> np.ndarray:
    """`merged` reduced to fit in THUMBNAIL_MAX on both sides.

    Nearest neighbour, by indexing with a computed row and column list. A
    thumbnail is a preview a file browser draws at a few dozen pixels, so what
    matters here is that it costs one array index rather than a resampling
    pass; `ops/` owns real resizing, and `io/` has no business importing it.
    """
    height, width, _ = merged.shape
    if height <= THUMBNAIL_MAX and width <= THUMBNAIL_MAX:
        return merged
    scale = max(height / THUMBNAIL_MAX, width / THUMBNAIL_MAX)
    rows = max(1, int(height / scale))
    cols = max(1, int(width / scale))
    ys = (np.arange(rows) * height) // rows
    xs = (np.arange(cols) * width) // cols
    return merged[ys][:, xs]


def _stack_xml(size: Size, layers: list[Layer], groups: tuple[LayerGroup, ...]) -> bytes:
    """`stack.xml` for a bottom-first layer list, written topmost first."""
    image = ET.Element(
        "image",
        {
            "version": GROUPED_ORA_VERSION if groups else ORA_VERSION,
            "w": str(size.w),
            "h": str(size.h),
        },
    )
    stacks: dict[int | None, ET.Element] = {None: ET.SubElement(image, "stack")}
    by_uid = {group.uid: group for group in groups}

    def stack_for(uid: int | None) -> ET.Element:
        if uid not in stacks:
            group = by_uid[uid]
            mode = group.blend_mode
            attrs = {
                "name": group.name,
                "opacity": _opacity_text(group.opacity),
                "visibility": "visible" if group.visible else "hidden",
                "isolation": "auto" if mode is None else "isolate",
            }
            if mode is not None:
                attrs["composite-op"] = composite_op(mode)
            stacks[uid] = ET.SubElement(stack_for(group.parent), "stack", attrs)
        return stacks[uid]

    for index in reversed(range(len(layers))):
        layer = layers[index]
        # The first leaf met in a group's contiguous run sets its position.
        ET.SubElement(
            stack_for(layer.group_uid),
            "layer",
            {
                "name": layer.name,
                "src": layer_member(index),
                # Always the origin: every layer this program holds is
                # canvas-sized, so there is no sub-rectangle to place.
                "x": "0",
                "y": "0",
                "opacity": _opacity_text(layer.opacity),
                "visibility": "visible" if layer.visible else "hidden",
                "composite-op": composite_op(layer.blend_mode),
            },
        )
    return ET.tostring(image, encoding="UTF-8", xml_declaration=True)


def document_to_ora(doc: Document) -> tuple[bytes, dict[str, bytes]]:
    """Split a document into its `stack.xml` and its binary members.

    Returned rather than written so the container layout and the file-level
    write stay separable, and so a test can inspect what a document turns into
    without going through a filesystem.

    An indexed document is expanded through `to_rgba` first, whose colours are
    exact: nothing is requantised in either direction, and the loss `losses()`
    reports is the index identity rather than any pixel.
    """
    doc.sync_save_bit_depth()
    doc.validate()

    layers = to_rgba(doc).layers if doc.kind is PixelKind.INDEX8 else doc.layers

    members = {
        layer_member(i): _encode_rgba(layer.pixels)
        for i, layer in enumerate(layers)
    }
    groups = tuple(
        replace(group, blend_mode=BlendMode.NORMAL) if _faded_pass_through(group) else group
        for group in doc.layer_groups
    )
    # Viewers using the preview must see the same stack as editors reopening it.
    merged = flatten_rgba(layers, doc.size, groups=groups)
    members[MERGED_MEMBER] = _encode_rgba(merged)
    members[THUMBNAIL_MEMBER] = _encode_rgba(_thumbnail(merged))
    return _stack_xml(doc.size, layers, groups), members


# ----------------------------------------------------------------------
# OpenRaster -> Document
# ----------------------------------------------------------------------


def _layer_rgba(data: bytes) -> np.ndarray:
    """A layer member's pixels as straight RGBA, whatever PNG it arrived as.

    Krita and GIMP both write colour type 6, but nothing in the spec says a
    layer has to be one, and a reader that assumed it would fail on a file
    that is otherwise perfectly valid.
    """
    img = decode(data)
    pixels = img.pixels
    if img.color_type == 6:
        return np.ascontiguousarray(pixels, dtype=np.uint8)
    if img.color_type == 3:
        if img.palette is None:
            raise OraError("a layer is stored as indexed PNG with no palette")
        return Palette.from_rgb_bytes(img.palette, img.trns).lut_straight[pixels]

    rgba = np.zeros((img.height, img.width, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    if img.color_type == 2:
        rgba[:, :, :3] = pixels
    elif img.color_type == 0:
        rgba[:, :, :3] = pixels[:, :, None]
    elif img.color_type == 4:
        rgba[:, :, :3] = pixels[:, :, :1]
        rgba[:, :, 3] = pixels[:, :, 1]
    else:
        raise OraError(f"a layer is stored as PNG colour type {img.color_type}")
    return rgba


def _placed(pixels: np.ndarray, size: Size, x: int, y: int) -> tuple[np.ndarray, bool]:
    """`pixels` pasted into a transparent canvas-sized buffer at `x`,`y`.

    The second value is whether anything was cropped, which the caller turns
    into a warning naming the layer.
    """
    canvas = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    height, width, _ = pixels.shape
    dst_x0, dst_y0 = max(0, x), max(0, y)
    dst_x1, dst_y1 = min(size.w, x + width), min(size.h, y + height)
    cropped = (
        x < 0 or y < 0 or x + width > size.w or y + height > size.h
    )
    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = pixels[
            dst_y0 - y : dst_y1 - y, dst_x0 - x : dst_x1 - x
        ]
    return canvas, cropped


def _int_attr(element: ET.Element, name: str, default: int = 0) -> int:
    text = element.get(name)
    if text is None:
        return default
    try:
        return int(float(text))
    except ValueError:
        raise OraError(f"{name}={text!r} in stack.xml is not a number")


def _collect(stack: ET.Element, warnings: list[str]) -> tuple[list[dict], tuple[LayerGroup, ...]]:
    """Collect layers topmost first, keeping groups up to the model's limit."""
    # Prune wrappers with no pixel descendants, even when they nest other
    # empty stacks. Neither walk recurses on the input XML's unbounded depth.
    stacks = [stack]
    for parent in stacks:
        stacks.extend(parent.iterfind("stack"))
    nonempty = set()
    for parent in reversed(stacks):
        if any(child.tag == "layer" or child in nonempty for child in parent):
            nonempty.add(parent)

    entries: list[dict] = []
    groups: list[LayerGroup] = []
    pending = [(child, None, 1, 1.0, True) for child in reversed(stack)]
    while pending:
        child, parent_uid, depth, inherited_opacity, inherited_visible = pending.pop()
        if child.tag == "layer":
            entries.append(
                {
                    "name": child.get("name", "Layer"),
                    "src": child.get("src"),
                    "x": _int_attr(child, "x"),
                    "y": _int_attr(child, "y"),
                    "opacity": inherited_opacity * _opacity_of(child),
                    "visible": inherited_visible and child.get("visibility") != "hidden",
                    "op": child.get("composite-op", NORMAL_OP),
                    "group_uid": parent_uid,
                }
            )
        elif child.tag == "stack":
            if child not in nonempty:
                if EMPTY_GROUP_WARNING not in warnings:
                    warnings.append(EMPTY_GROUP_WARNING)
                continue
            opacity = inherited_opacity * _opacity_of(child)
            visible = inherited_visible and child.get("visibility") != "hidden"
            if depth > MAX_GROUP_DEPTH:
                if GROUPS_FLATTENED_WARNING not in warnings:
                    warnings.append(GROUPS_FLATTENED_WARNING)
            else:
                name = child.get("name", "Layer Group")
                isolation = child.get("isolation", "isolate")
                mode = None
                if isolation != "auto":
                    if isolation != "isolate":
                        warnings.append(UNKNOWN_ISOLATION_WARNING.format(
                            name=name, isolation=isolation
                        ))
                    op = child.get("composite-op", NORMAL_OP)
                    mode = BLEND_MODES.get(op)
                    if mode is None:
                        warnings.append(UNKNOWN_GROUP_BLEND_WARNING.format(name=name, op=op))
                        mode = BlendMode.NORMAL
                group = LayerGroup(
                    uid=next_uid(), name=name, parent=parent_uid, visible=visible,
                    opacity=1.0 if mode is None else opacity, blend_mode=mode,
                )
                groups.append(group)
                parent_uid = group.uid
                # Visibility is now on the retained group. An isolated group
                # also consumed the fade; its children render at local opacity.
                visible = True
                if mode is not None:
                    opacity = 1.0
            pending.extend(
                (member, parent_uid, depth + 1, opacity, visible)
                for member in reversed(child)
            )
    return entries, tuple(groups)


def _opacity_of(element: ET.Element) -> float:
    text = element.get("opacity")
    if text is None:
        return 1.0
    try:
        return min(1.0, max(0.0, float(text)))
    except ValueError:
        raise OraError(f"opacity={text!r} in stack.xml is not a number")


def document_from_ora(stack_xml: bytes, members, path: str | None = None) -> Document:
    """Rebuild a document from `stack.xml` and a member reader.

    `members` is called with a member name and returns its bytes, raising
    `KeyError` if it is absent, a plain function rather than a mapping so a
    reader can pull members out of an open archive one at a time instead of
    holding a whole multi-layer document's worth of blobs in memory twice.

    **`doc.source` stays `None`**, for the reason `bmp_doc.py`'s own docstring
    sets out at length: `SourceInfo.color_type` and `bit_depth` are typed as
    *PNG's* integers and are read unguarded by `choose_color_type`. `path` is
    accepted for symmetry with the other bridges and is deliberately unused:
    recording it would mean a `SourceInfo`.
    """
    # Entity declarations need a DTD, so refusing one closes the whole
    # expansion-bomb family on a file the user only asked to look at.
    if b"<!DOCTYPE" in stack_xml or b"<!ENTITY" in stack_xml:
        raise OraError(f"{STACK_MEMBER} carries a document type declaration")
    try:
        image = ET.fromstring(stack_xml)
    except ET.ParseError as exc:
        raise OraError(f"{STACK_MEMBER} is not valid XML: {exc}")
    if image.tag != "image":
        raise OraError(f"{STACK_MEMBER} has a {image.tag!r} root, expected 'image'")

    width, height = _int_attr(image, "w", 0), _int_attr(image, "h", 0)
    if width <= 0 or height <= 0:
        raise OraError(f"{STACK_MEMBER} declares no usable image size")
    size = Size(width, height)

    stack = image.find("stack")
    if stack is None:
        raise OraError(f"{STACK_MEMBER} has no stack element")

    warnings: list[str] = []
    entries, groups = _collect(stack, warnings)
    if not entries:
        raise OraError(f"{STACK_MEMBER} lists no layers")

    layers = []
    # Reversed, because the manifest runs topmost first and this program's
    # model runs bottom first.
    for entry in reversed(entries):
        if not entry["src"]:
            raise OraError("a layer in stack.xml names no src")
        try:
            data = members(entry["src"])
        except KeyError:
            raise OraError(
                f"a layer names a member {entry['src']!r} that is not in the file"
            )
        pixels, cropped = _placed(
            _layer_rgba(data), size, entry["x"], entry["y"]
        )
        if cropped:
            warnings.append(CROPPED_WARNING.format(name=entry["name"]))
        mode = BLEND_MODES.get(entry["op"])
        if mode is None:
            # Krita and GIMP both write blend modes of their own outside the
            # SVG set, so this is an ordinary file rather than a broken one.
            warnings.append(
                UNKNOWN_BLEND_WARNING.format(name=entry["name"], op=entry["op"])
            )
            mode = BlendMode.NORMAL
        layers.append(
            Layer(
                pixels=pixels,
                name=entry["name"],
                visible=entry["visible"],
                opacity=entry["opacity"],
                blend_mode=mode,
                group_uid=entry["group_uid"],
            )
        )

    doc = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=layers,
        palette=None,
        save_bit_depth=8,
        # The topmost layer, which is what every editor that shows a stack
        # selects on open, rather than the bottom of the model's own order.
        active_index=len(layers) - 1,
        source=None,
        warnings=warnings,
        layer_groups=groups,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def refusal(doc: Document) -> str | None:
    """None: OpenRaster writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to an OpenRaster file, atomically."""
    stack_xml, members = document_to_ora(doc)
    with writing_zip(path, MIMETYPE) as zf:
        write_member(zf, STACK_MEMBER, stack_xml)
        for name in sorted(members):
            write_member(zf, name, members[name])


def load(path: str | os.PathLike) -> Document:
    """Read an OpenRaster file into an editable Document."""
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as zf:
            mimetype = read_mimetype(zf)
            if mimetype is None:
                raise OraError(
                    f"this zip archive is not an {FORMAT_NAME}: it has no "
                    f"{MIMETYPE_MEMBER} member"
                )
            if mimetype != MIMETYPE:
                raise OraError(
                    f"this file declares itself as {mimetype!r}, not an "
                    f"{FORMAT_NAME}"
                )
            try:
                stack_xml = zf.read(STACK_MEMBER)
            except KeyError:
                raise OraError(f"no {STACK_MEMBER} in the file")
            return document_from_ora(stack_xml, zf.read, path=str(path))
    except zipfile.BadZipFile as exc:
        raise OraError(f"not a readable {FORMAT_NAME}: {exc}")
