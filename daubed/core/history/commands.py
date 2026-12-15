"""Document edits that record themselves.

Every function here does exactly what the matching `Document` method does, then
pushes the item that reverses it onto `document.history`. `Document` itself
stays unaware of undo: it is the model, and a model that recorded its own
history could not be used to *replay* history without recording the replay.

**This module exists so there is one implementation, not two.** The alternative
is the UI hand-building a `StructuralItem` at each call site and the test suite
hand-building its own to check the tiers, at which point the tests prove the
item types work and prove nothing at all about what the menus do. Here, the
coverage test and the Layers panel call the same function.

The `description` strings are what the Edit menu shows after "Undo", so they
are the user's name for the operation rather than the method's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from daubed.core import color_profile, layer_merge
from daubed.core.color_profile import ColorProfile
from daubed.core.document import INVALIDATED_BY, Document, depth_for, save_flatten
from daubed.core.frames import MAX_LOOP_COUNT
from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.history.group import GroupItem
from daubed.core.history.item import HistoryError, HistoryItem
from daubed.core.history.parametric import LayerTransformItem, ParametricItem
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.scratch import CloneScratch, TileScratch
from daubed.core.history.snapshot import MultiSnapshotItem, SnapshotItem
from daubed.core.history.structural import DocumentScalars, StructuralItem, TreeItem, TreeState
from daubed.core.layer import Layer, PixelKind, next_uid
from daubed.core.layer_tree import (
    MAX_GROUP_DEPTH,
    LayerGroup,
    _siblings,
    active_group,
    check_tree,
    first_blocking_group,
    insertion_group,
    span,
)
from daubed.core.resolution import PHYS_CHUNK_TYPE
from daubed.core.selection import pack_mask

if TYPE_CHECKING:  # pragma: no cover - typing only
    from daubed.core.geom_ops import Geometry
    from daubed.core.layer_transform import LayerTransform


def _default_insertion(document: Document) -> tuple[int, int | None]:
    group = active_group(document)
    if group is not None:
        return span(document.layers, document.layer_groups, group.uid)[1], group.uid
    at = document.active_index + 1
    return at, insertion_group(document, at)


def add_layer(
    document: Document,
    layer: Layer,
    index: int | None = None,
    *,
    description: str = "Add Layer",
) -> int:
    active_before = document.active_index
    if index is None:
        at, parent = _default_insertion(document)
    else:
        at = max(0, min(index, len(document.layers)))
        parent = insertion_group(document, at, use_active_group=False)
    if (document.layer_index_by_uid(layer.uid) is not None
            or any(group.uid == layer.uid for group in document.layer_groups)):
        raise ValueError("this layer is already in the document")
    old_parent = layer.group_uid
    at = document.add_layer(layer, at)
    layer.set_group(parent)
    document.active_group = None
    document.history.push(
        StructuralItem(
            inserted=((at, layer),),
            active_before=active_before,
            active_after=document.active_index,
            description=description,
            inserted_group_changes=(
                ((layer, old_parent, parent),) if old_parent != parent else ()
            ),
        )
    )
    return at


def add_layers(
    document: Document,
    layers: list[Layer],
    *,
    description: str = "Import Layers",
) -> None:
    """Insert every layer in `layers` above the active layer as one step.

    A generalisation of `add_layer`: `StructuralItem.inserted` already holds a
    tuple of `(index, layer)` pairs, so N arrivals are the same item shape as
    one. Applied directly through the item rather than by calling
    `document.add_layer` N times, the same reason `replace_all_layers` builds
    its item directly: `Document` has no bulk-insert mutator, and looping a
    single-layer one would touch the document N times for what is one user
    action and one undo step.

    No `save_bit_depth` promotion here, deliberately: `depth_for(max_index,
    entries)` is invariant under `max_index` for any index a valid document can
    hold (every index is < `entries` by construction, and `entries` alone
    already forces at least that depth), and every layer this function is
    handed comes from `importing.plan_import`, whose indices are always drawn
    from the target's own existing palette. There is no `max_index` an import
    can introduce that was not already representable. `document.validate()`
    below is the belt this reasoning wears anyway.
    """
    if not layers:
        return
    active_before = document.active_index
    start, parent = _default_insertion(document)
    # Validate the incoming layers at their prospective placement without
    # changing either the document or the caller's objects on refusal.
    if len({layer.uid for layer in (*document.layers, *layers)}) != len(document.layers) + len(
        layers
    ):
        raise ValueError("cannot insert layers with duplicate uids")
    pending = document.layers[:start] + [
        dataclasses.replace(layer, group_uid=parent) for layer in layers
    ] + document.layers[start:]
    dataclasses.replace(document, layers=pending, active_index=start).validate()
    inserted = tuple((start + offset, layer) for offset, layer in enumerate(layers))

    item = StructuralItem(
        inserted=inserted,
        active_before=active_before,
        active_after=inserted[-1][0],
        description=description,
        inserted_group_changes=tuple(
            (layer, layer.group_uid, parent) for layer in layers if layer.group_uid != parent
        ),
    )
    item.apply(document, forward=True)
    document.active_group = None
    document.history.push(item)


class LayerWriteRefused(Exception):
    """A layer write the document's current state rules out, not a malformed call.

    `reason` is a short machine-readable word (`"locked"`, `"ambiguous"`,
    `"no-anchor"`, plus the window's `"closed"` and `"busy"`); the message is a
    sentence an addon can show a user as it stands.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _named(document: Document, name: str) -> list[int]:
    return [i for i, layer in enumerate(document.layers) if layer.name == name]


def put_layer_check(
    document: Document,
    name: str,
    pixels: np.ndarray,
    *,
    below: str | None = None,
    above: str | None = None,
) -> None:
    """Raise what `put_layer` would refuse, touching nothing.

    Separate from `put_layer` (the `merge_down_refusal` shape) because a window
    must refuse *before* committing a live tool, and the commit must land
    before the apply. `ValueError`/`TypeError` for a malformed call,
    `LayerWriteRefused` for a refusal the document's state causes.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("a layer name must be a non-empty string")
    if below is not None and above is not None:
        raise ValueError("give at most one of below= and above=")
    if not isinstance(pixels, np.ndarray):
        raise TypeError(f"pixels must be a numpy array, got {type(pixels).__name__}")
    if pixels.dtype != np.uint8:
        raise TypeError(f"pixels must be uint8, got {pixels.dtype}")
    h, w = document.size.h, document.size.w
    if document.kind is PixelKind.INDEX8:
        if pixels.shape != (h, w):
            raise ValueError(
                f"an indexed document wants ({h}, {w}) indices, got shape {pixels.shape}"
            )
        entries = len(document.palette) if document.palette is not None else 0
        if pixels.size and int(pixels.max()) >= entries:
            raise ValueError(
                f"index {int(pixels.max())} is past this palette's {entries} entries"
            )
    elif pixels.shape != (h, w, 4):
        raise ValueError(
            f"a truecolour document wants ({h}, {w}, 4) RGBA, got shape {pixels.shape}"
        )
    # A layer's own buffer, edited in place, would compare equal and record nothing.
    if any(np.shares_memory(pixels, layer.pixels) for layer in document.layers):
        raise ValueError("pixels must be a copy, not a layer's own array")

    found = _named(document, name)
    if len(found) > 1:
        raise LayerWriteRefused(
            "ambiguous", f"{len(found)} layers are named {name!r}, so which to update is unclear."
        )
    if found:
        target = document.layers[found[0]]
        if target.locked:
            raise LayerWriteRefused("locked", f"Layer {name!r} is locked.")
        group = first_blocking_group(document, target, locked_only=True)
        if group is not None:
            raise LayerWriteRefused("locked", f'Layer group "{group.name}" is locked.')
        return
    anchor = below if below is not None else above
    if anchor is not None:
        at = _named(document, anchor)
        if not at:
            raise LayerWriteRefused("no-anchor", f"There is no layer named {anchor!r}.")
        if len(at) > 1:
            raise LayerWriteRefused(
                "ambiguous", f"{len(at)} layers are named {anchor!r}, so where to add is unclear."
            )


def put_layer(
    document: Document,
    name: str,
    pixels: np.ndarray,
    *,
    below: str | None = None,
    above: str | None = None,
    description: str | None = None,
) -> str:
    """Add a layer named `name`, or replace the pixels of the one already so
    named, as one undo step. Returns `"added"`, `"replaced"` or `"unchanged"`.

    A replace keeps the layer's position, visibility, opacity and blend mode;
    `below`/`above` place an *added* layer only. The active layer never moves:
    an addon refreshing a reference layer must not send the artist's next
    stroke into it. Identical pixels record nothing, so a caller re-running on
    its own change events cannot loop.
    """
    put_layer_check(document, name, pixels, below=below, above=above)
    found = _named(document, name)
    if found:
        changed = replace_layer_pixels(
            document, found[0], pixels, description=description or "Update Layer"
        )
        return "replaced" if changed else "unchanged"

    if below is not None:
        at = _named(document, below)[0]
        parent = insertion_group(document, at, below=True)
    elif above is not None:
        at = _named(document, above)[0] + 1
        parent = insertion_group(document, at, use_active_group=False)
    else:
        at, parent = _default_insertion(document)
    active = document.active_index
    item = StructuralItem(
        inserted=((at, Layer(pixels=pixels.copy(), name=name, group_uid=parent)),),
        active_before=active,
        active_after=active + (1 if at <= active else 0),
        description=description or "Add Layer",
    )
    item.apply(document, forward=True)
    # An addon keeps the original active layer. If it extended the active
    # group's top, that layer no longer represents the group row.
    if (selected := active_group(document)) is not None:
        if (
            document.active_index
            != span(document.layers, document.layer_groups, selected.uid)[1] - 1
        ):
            document.active_group = None
    document.history.push(item)
    document.validate()
    return "added"


Node = tuple[Literal["layer", "group"], int]


def _record_tree(document: Document, after: TreeState, description: str) -> bool:
    before = TreeState.of(document)
    if before.members == after.members and before.groups == after.groups:
        return False
    item = TreeItem(before, after, description)
    item.apply(document, forward=True)
    document.history.push(item)
    return True


class _TreeEdit:
    """Order immediate children in scratch space, then commit one flat stack.

    Working with siblings keeps a group run indivisible. A crossing edits a
    parent link and a sibling list, not a flat index inside a different run.
    Nothing here changes a live layer; even a move that exceeds the depth cap
    after several crossings leaves the document as it was.
    """

    def __init__(self, document: Document) -> None:
        self.nodes = {node.uid: node for node in (*document.layer_groups, *document.layers)}
        self.children = {
            uid: [node.uid for node in members]
            for uid, members in _siblings(document.layers, document.layer_groups).items()
        }
        self.parents = {uid: parent for parent, members in self.children.items() for uid in members}
        self.collapsed = document.collapsed_groups

    def select(self, nodes: Sequence[Node]) -> list[int]:
        chosen = set()
        for kind, uid in nodes:
            cls = {"layer": Layer, "group": LayerGroup}.get(kind)
            if cls is None or not isinstance(self.nodes.get(uid), cls):
                raise ValueError(f"unknown layer tree node: {kind!r}, {uid}")
            chosen.add(uid)

        def walk(parent):
            for uid in self.children[parent]:
                if uid in chosen:
                    yield uid
                elif uid in self.children:
                    yield from walk(uid)

        return list(walk(None))

    def detach(self, uid: int) -> int | None:
        parent = self.parents.pop(uid)
        self.children[parent].remove(uid)
        return parent

    def prune(self, parent: int | None) -> None:
        while parent is not None and not self.children[parent]:
            parent = self.detach(parent)

    def insert(self, uid: int, parent: int | None, at: int) -> None:
        self.children[parent].insert(at, uid)
        self.parents[uid] = parent

    def insert_next_to(self, uid: int, anchor: int, direction: int) -> None:
        parent = self.parents[anchor]
        at = self.children[parent].index(anchor) + (direction == 1)
        self.insert(uid, parent, at)

    def depth(self, uid: int | None) -> int:
        depth = 0
        while uid is not None:
            depth += 1
            uid = self.parents[uid]
        return depth

    def group_fits(self, chosen: list[int]) -> bool:
        def height(uid):
            return 1 + max(map(height, self.children[uid])) if uid in self.children else 0

        return (
            self.depth(self.parents[chosen[-1]]) + 1 + max(map(height, chosen)) <= MAX_GROUP_DEPTH
        )

    def step(self, uid: int, direction: int, chosen: set[int]) -> None:
        parent = self.parents[uid]
        siblings = self.children[parent]
        ahead = siblings.index(uid) + direction
        if 0 <= ahead < len(siblings):
            neighbour = siblings[ahead]
            if neighbour in chosen:
                return
            self.detach(uid)
            if neighbour in self.children and neighbour not in self.collapsed:
                at = 0 if direction == 1 else len(self.children[neighbour])
                self.insert(uid, neighbour, at)
            else:
                self.insert_next_to(uid, neighbour, direction)
        elif parent is not None:
            self.detach(uid)
            self.insert_next_to(uid, parent, direction)
            self.prune(parent)

    def record(self, document: Document, description: str, *, active: int | None = None,
               fallback: int | None = None) -> bool:
        members = []
        groups = {}
        active_indices = {}

        def walk(parent):
            for uid in self.children[parent]:
                node = self.nodes[uid]
                if isinstance(node, Layer):
                    members.append((node, parent))
                else:
                    groups[uid] = (
                        node if node.parent == parent else dataclasses.replace(node, parent=parent)
                    )
                    walk(uid)
                active_indices[uid] = len(members) - 1

        walk(None)
        # Preserve the side table's order and reuse it when only the stack moved.
        after_groups = tuple(groups[uid] for uid in self.nodes if uid in groups)
        if after_groups == document.layer_groups:
            after_groups = document.layer_groups
        if active is None:
            selected = active_group(document)
            active = (
                selected.uid
                if selected is not None and selected.uid in groups
                else document.active_layer.uid
            )
        if fallback is None:
            fallback = document.active_index
        at = active_indices.get(active, min(fallback, len(members) - 1))
        after = TreeState(tuple(members), after_groups, at, active if active in groups else None)
        return _record_tree(document, after, description)


def can_group_layers(document: Document, nodes: Sequence[Node]) -> bool:
    edit = _TreeEdit(document)
    chosen = edit.select(nodes)
    return bool(chosen) and edit.group_fits(chosen)


def group_layers(
    document: Document, nodes: Sequence[Node], *, name: str | None = None
) -> str | None:
    """Group the topmost selected nodes; return a message if they were gathered."""
    edit = _TreeEdit(document)
    chosen = edit.select(nodes)
    if not chosen:
        return None
    if not edit.group_fits(chosen):
        raise ValueError(f"layer group exceeds depth {MAX_GROUP_DEPTH}")
    parent = edit.parents[chosen[-1]]
    siblings = edit.children[parent]
    top = siblings.index(chosen[-1])
    gathered = siblings[max(0, top + 1 - len(chosen)):top + 1] != chosen

    # Keep the topmost node as an anchor until every other node is detached.
    # An emptied sibling group then disappears before the insertion is placed.
    emptied = [edit.detach(uid) for uid in chosen[:-1]]
    for previous in emptied:
        if previous is not None and previous in edit.parents:
            edit.prune(previous)
    group = LayerGroup(next_uid(), "Layer Group" if name is None else name, parent=parent)
    edit.nodes[group.uid] = group
    edit.insert_next_to(group.uid, chosen[-1], 1)
    edit.detach(chosen[-1])
    edit.children[group.uid] = chosen
    edit.parents.update(dict.fromkeys(chosen, group.uid))
    edit.record(document, "Group Layers", active=group.uid)
    if gathered:
        return "The selected layers were gathered together to make the layer group."
    return None


def ungroup(document: Document, group_uid: int) -> str | None:
    """Replace the group with its immediate children, keeping their order."""
    edit = _TreeEdit(document)
    edit.select([("group", group_uid)])
    group = edit.nodes[group_uid]
    parent = edit.parents[group_uid]
    siblings = edit.children[parent]
    at = siblings.index(group_uid)
    edit.detach(group_uid)
    for uid in edit.children[group_uid]:
        edit.insert(uid, parent, at)
        at += 1
    edit.record(document, "Ungroup Layers")
    if group.opacity != 1.0 or group.blend_mode is not None:
        return "The layer group's opacity and blend mode no longer apply."
    return None


def remove_nodes(
    document: Document, nodes: Sequence[Node], *, description: str = "Delete Layers"
) -> list[Layer]:
    """Delete whole selected runs and any ancestors left empty, in one step."""
    edit = _TreeEdit(document)
    chosen = edit.select(nodes)
    if not chosen:
        return []
    removed_uids = set()

    def collect(uid):
        if uid in edit.children:
            for child in edit.children[uid]:
                collect(child)
        else:
            removed_uids.add(uid)

    for uid in chosen:
        collect(uid)
    if len(removed_uids) == len(document.layers):
        raise ValueError("cannot remove every layer in a document")
    removed = [layer for layer in document.layers if layer.uid in removed_uids]
    fallback = document.layers.index(removed[0])
    for uid in chosen:
        edit.prune(edit.detach(uid))
    edit.record(document, description, fallback=fallback)
    return removed


def _node_move(document: Document, nodes: Sequence[Node], to) -> tuple[_TreeEdit, bool]:
    if to not in MOVE_DIRECTIONS:
        raise ValueError(f"cannot move layers by {to!r}: use one of {MOVE_DIRECTIONS}")
    edit = _TreeEdit(document)
    before = {uid: tuple(children) for uid, children in edit.children.items()}
    chosen = edit.select(nodes)
    selected = set(chosen)
    if to in ("top", "bottom"):
        for siblings in edit.children.values():
            indices = [i for i, uid in enumerate(siblings) if uid in selected]
            if indices:
                siblings[:] = [siblings[i] for i in moved_layer_order(len(siblings), indices, to)]
    else:
        # Leading edge first, so selected neighbours can follow one another
        # instead of swapping or taking a second step inside the next group.
        for uid in reversed(chosen) if to == 1 else chosen:
            edit.step(uid, to, selected)
    return edit, any(
        tuple(edit.children[uid]) != before[uid] for uid in (None, *edit.parents)
        if uid in edit.children
    )


def nodes_would_move(document: Document, nodes: Sequence[Node], to) -> bool:
    """Whether the move changes the tree, before the depth limit is asked:
    `can_move_nodes` false with this true means only the depth refuses it."""
    return _node_move(document, nodes, to)[1]


def can_move_nodes(document: Document, nodes: Sequence[Node], to) -> bool:
    edit, moved = _node_move(document, nodes, to)
    return moved and all(
        edit.depth(uid) <= MAX_GROUP_DEPTH for uid in edit.parents if uid in edit.children
    )


def move_nodes(
    document: Document, nodes: Sequence[Node], to, *, description: str = "Reorder Layers"
) -> bool:
    """Step across group boundaries, or move to an edge within each parent."""
    edit, moved = _node_move(document, nodes, to)
    return moved and edit.record(document, description)


def duplicate_nodes(
    document: Document, nodes: Sequence[Node], *, description: str = "Duplicate Layers"
) -> list[Node]:
    """Deep-copy the topmost selected nodes immediately above their sources."""
    edit = _TreeEdit(document)
    chosen = edit.select(nodes)
    if not chosen:
        return []
    copies = {}

    def duplicate(uid):
        node = edit.nodes[uid]
        if isinstance(node, Layer):
            copy = node.duplicate()
        else:
            copy = dataclasses.replace(node, uid=next_uid(), name=f"{node.name} copy")
        edit.nodes[copy.uid] = copy
        if isinstance(node, LayerGroup):
            edit.children[copy.uid] = []
            for child in edit.children[uid]:
                edit.insert(duplicate(child), copy.uid, len(edit.children[copy.uid]))
        copies[uid] = copy.uid
        return copy.uid

    inserted: list[Node] = []
    for uid in chosen:
        copy = duplicate(uid)
        edit.insert_next_to(copy, uid, 1)
        inserted.append(("group" if uid in edit.children else "layer", copy))
    selected = active_group(document)
    active = selected.uid if selected is not None else document.active_layer.uid
    # If an explicitly selected ancestor subsumed the active row, activate
    # that ancestor's copy. Otherwise no topmost copy would stay selected.
    while active is not None and active not in chosen:
        active = edit.parents[active]
    edit.record(document, description, active=copies.get(active, inserted[-1][1]))
    return inserted


def replace_layer_pixels(
    document: Document, index: int, pixels: np.ndarray, *, description: str
) -> bool:
    """Overwrite `document.layers[index]`'s pixels with `pixels` and record it.

    Records only what changed, as a `PixelDiffItem` unless `_prefers_diff_tier`
    says a whole-layer snapshot is cheaper. Returns False, with nothing
    touched, when no pixel differs.
    """
    document.check_index(index)
    layer = document.layers[index]
    old = layer.pixels
    if layer.kind is PixelKind.RGBA8:
        a = np.ascontiguousarray(old).view(np.uint32)[..., 0]
        b = np.ascontiguousarray(pixels).view(np.uint32)[..., 0]
        mask = a != b
    else:
        mask = old != pixels
    bounds = bounding_rect_of_mask(mask)
    if bounds.is_empty:
        return False
    window = mask[bounds.slices()]
    packed = None if window.all() else pack_mask(window)
    stored = old[bounds.slices()][window]
    diff_bytes = stored.nbytes + (0 if packed is None else packed.nbytes)
    if _prefers_diff_tier(layer.pixels.nbytes, diff_bytes):
        old[...] = pixels
        layer.touch()
        record_pixel_diff(document, bounds, packed, stored, index, description=description)
        return True
    before = layer.clone_content()
    old[...] = pixels
    layer.touch()
    record_snapshot(document, before, index, description=description)
    return True


def remove_layer(
    document: Document, index: int, *, description: str = "Delete Layer"
) -> Layer:
    document.check_index(index)
    layer = document.layers[index]
    if layer.group_uid is not None and len(document.layers) > 1:
        # The direct parent can only become empty when its entire run goes.
        lo, hi = span(document.layers, document.layer_groups, layer.group_uid)
        if hi - lo == 1:
            return remove_nodes(document, [("layer", layer.uid)], description=description)[0]
    active_before = document.active_index
    removed = document.remove_layer(index)
    document.active_group = None
    document.history.push(
        StructuralItem(
            removed=((index, removed),),
            active_before=active_before,
            active_after=document.active_index,
            description=description,
        )
    )
    return removed


def move_layer(
    document: Document,
    from_index: int,
    to_index: int,
    *,
    description: str = "Reorder Layer",
) -> bool:
    """Returns whether anything moved: `Document.move_layer` clamps its
    target and does nothing at all when that lands back on the source, and
    recording a no-op would put an undo step in front of the user that appears
    to do nothing when they take it."""
    document.check_index(from_index)
    clamped = max(0, min(to_index, len(document.layers) - 1))
    if document.layer_groups:
        edit = _TreeEdit(document)
        node = document.layers[from_index].uid
        delta = to_index - from_index
        if delta in (1, -1):
            edit.step(node, delta, {node})
        elif clamped != from_index:
            anchor = document.layers[clamped].uid
            parent = edit.detach(node)
            edit.insert_next_to(node, anchor, 1 if delta > 0 else -1)
            edit.prune(parent)
        return edit.record(document, description, active=node)
    if clamped == from_index:
        return False
    active_before = document.active_index
    layer = document.layers[from_index]
    document.move_layer(from_index, clamped)
    document.history.push(
        StructuralItem(
            removed=((from_index, layer),),
            inserted=((clamped, layer),),
            active_before=active_before,
            active_after=document.active_index,
            description=description,
        )
    )
    return True


def duplicate_layer(
    document: Document, index: int, *, description: str = "Duplicate Layer"
) -> int:
    active_before = document.active_index
    at = document.duplicate_layer(index)
    document.active_group = None
    document.history.push(
        StructuralItem(
            # The copy the document made, not a fresh duplicate() call: calling
            # it again would mint a different uid, and redo would then reinsert
            # a layer no other item in the stack can find.
            inserted=((at, document.layers[at]),),
            active_before=active_before,
            active_after=document.active_index,
            description=description,
        )
    )
    return at


def merge_down(
    document: Document, index: int, *, description: str = "Merge Layer Down"
) -> Layer:
    """Raises `layer_merge.MergeRefused`, with nothing changed, for any text
    `Document.merge_down_refusal` gives above the bottom layer (index 0 is a
    plain `ValueError`). Its rounding refusal depends on pixels, so a caller
    that lands a live tool first must catch it."""
    document.check_index(index)
    if index == 0:
        raise ValueError("the bottom layer has nothing to merge down into")
    active_before = document.active_index
    lower = document.layers[index - 1]
    upper = document.layers[index]
    merged = document.merge_down(index)
    document.active_group = None
    document.history.push(
        StructuralItem(
            removed=((index - 1, lower), (index, upper)),
            inserted=((index - 1, merged),),
            active_before=active_before,
            active_after=document.active_index,
            description=description,
        )
    )
    return merged


def flatten_image(
    document: Document, *, description: str = "Flatten Image"
) -> Layer:
    """Merge every layer into one as a single undo step.

    Undo puts back the original `Layer` objects, so each one returns with its
    uid, name, visibility, opacity, blend mode and pixels exactly as they were,
    hidden layers included.
    """
    if document.layer_groups:
        bottom = document.layers[0]
        merged = Layer(pixels=save_flatten(document), name=bottom.name, locked=bottom.locked)
        _record_tree(document, TreeState(((merged, None),), (), 0), description)
        return merged
    if len(document.layers) < 2:
        raise ValueError("a document with one layer has nothing to flatten")
    active_before = document.active_index
    before = tuple(enumerate(document.layers))
    merged = document.flatten()
    document.history.push(
        StructuralItem(
            removed=before,
            inserted=((0, merged),),
            active_before=active_before,
            active_after=document.active_index,
            description=description,
        )
    )
    return merged


def replace_all_layers(
    document: Document,
    layers: list[Layer],
    scalars: DocumentScalars,
    *,
    active_index: int | None = None,
    description: str = "Convert",
) -> None:
    """Swap the entire layer list and the document scalars in one step.

    What a colour-kind conversion is, structurally. It has to be one step
    rather than a layer at a time: `validate()` requires every layer's kind to
    match the document's, so a half-converted document is invalid, and an undo
    that walked back through that state would be too.

    **Also the one place `indices_renumbered_since_load` is set**: new indexed
    layers arriving with a different palette is what a reorder, remap or
    convert-to-indexed is, and after any of them an index may name a different
    entry than it did in the file. Decided here so no such command has to
    remember. Convert to Truecolour does not set it: its way back, a save
    through the former palette, keeps every entry's number, so bKGD still
    holds (hIST counts can drift where a pixel lands on a duplicate colour, as
    they do under any painting). Converting back explicitly does set it, even
    onto the former palette: a safe over-drop, kept for simplicity.
    """
    if len(layers) != len(document.layers):
        raise ValueError(
            "a conversion replaces each layer with its counterpart; got "
            f"{len(layers)} replacements for {len(document.layers)} layers"
        )
    scalars_before = DocumentScalars.of(document)
    if scalars.palette is not None and scalars.palette != scalars_before.palette:
        scalars = dataclasses.replace(scalars, indices_renumbered_since_load=True)
    before = tuple(enumerate(document.layers))
    after = tuple(enumerate(layers))
    item = StructuralItem(
        removed=before,
        inserted=after,
        active_before=document.active_index,
        active_after=(
            document.active_index if active_index is None else active_index
        ),
        scalars_before=scalars_before,
        scalars_after=scalars,
        description=description,
    )
    item.apply(document, forward=True)
    document.history.push(item)


def apply_geometry(
    document: Document,
    geometry: Geometry,
    *,
    description: str,
    invalidates: tuple[str, ...] = (),
) -> None:
    """Swap size, offsets, selection and every layer as one undo step.

    What a crop, canvas resize, scale, flip or rotate is, structurally: the
    same argument `replace_all_layers` already rests on, one boundary
    further. `validate()` requires a document's selection to lie inside its
    own rect, so a document caught between the old selection and the new size
    is invalid, and an undo walking through that state would be too.

    Built fresh from the document's *current* `DocumentScalars.of`, not from
    `geometry.scalars`: that field stays the plain kind/palette/depth bundle
    `convert.py` also uses, unchanged by any geometry op, so reusing it here
    would carry the document's pre-edit size/offsets/selection along for the
    ride instead of `geometry`'s.

    `invalidates` names which `INVALIDATED_BY` kinds this particular call
    counts as, so it is the caller, not this function or `geometry`, that
    decides what an operation means for the file's saved ancillary chunks. A
    scale changes how many pixels represent the image, so the caller passes
    `("resize",)` and this drops `pHYs`; a crop or canvas resize only changes
    extent, not density, so it passes nothing and the physical-size claim
    stays true.
    """
    current = DocumentScalars.of(document)
    source_ancillary = current.source_ancillary
    # **Computed from `invalidates` alone**, deliberately outside the
    # `source_ancillary is not None` guard below. A document with no source
    # but a set `resolution` would otherwise never reach the clearing, and
    # that combination is exactly what a document opened from a format
    # carrying no PNG provenance will be. Only the ancillary strip genuinely
    # needs a source to strip from.
    dropped_chunks = {chunk for kind in invalidates for chunk in INVALIDATED_BY[kind]}
    if source_ancillary is not None and invalidates:
        source_ancillary = tuple(
            (name, payload)
            for name, payload in source_ancillary
            if name not in dropped_chunks
        )
    # Derived from the dropped set rather than hardcoded against "resize", so
    # `INVALIDATED_BY` stays the single place that classification lives.
    # Stripping the chunk alone would be a bug now that a typed view exists:
    # the field would survive and the save path would re-insert a pHYs
    # claiming the pre-scale physical size.
    resolution = None if PHYS_CHUNK_TYPE in dropped_chunks else current.resolution
    scalars = dataclasses.replace(
        current,
        size=geometry.size,
        offsets=geometry.offsets,
        selection=geometry.selection,
        source_ancillary=source_ancillary,
        resolution=resolution,
    )
    replace_all_layers(document, geometry.layers, scalars, description=description)
    document.validate()


def convert_to_rgba(
    document: Document,
    *,
    restore_on_save: bool = False,
) -> None:
    """Expand an indexed document into truecolour, recording the whole swap.

    The palette and bit depth are remembered on the document as they go, so
    converting back needs no dialog. They are set *before* the item is applied
    so that an undo, which restores the real palette, leaves the memo
    harmlessly agreeing with it.

    `restore_on_save` is assigned to `Document.restore_indexed_on_save`
    unconditionally, and defaults to False, so every explicit conversion
    *clears* the flag: someone who chose Convert to Truecolour, or who
    answered the paste dialog, asked for a truecolour document and must be
    able to save one. The only caller passing True is the one converting a
    file the user merely opened. Arming it afterwards is the user's own call,
    through `Image > Save Back as Indexed`, which writes the field directly
    rather than reconverting.
    """
    from daubed.core import convert  # local: core.convert imports this module

    conversion = convert.to_rgba(document)
    # **Before the swap**, because the answer stops existing after it: this
    # asks which pixels will come back on a different index, and once the
    # document is truecolour the indices it would compare against are gone.
    # Computed for every conversion, not only the save-back one, because
    # `to_indexed` needs it too and has no other way to get an accurate answer.
    announced, message = convert.renumbering_warnings(document)
    if restore_on_save:
        # *Announced* only for the save-back case, though: a user who chose
        # truecolour deliberately is not promised a way home, so there is no
        # coming rewrite to warn them about yet.
        if announced is not None and announced not in document.warnings:
            document.warnings.append(announced)

    document.former_renumbering_warning = message
    # Keyed by the *new* layer's uid, which exists already: `_replacement`
    # mints one per converted layer and `conversion.layers` is built before
    # anything is swapped in. Read-only copies, since the old layers live on in
    # the undo record and an aliased array edited later would rewrite history.
    document.former_indices = {}
    for new_layer, old_layer in zip(conversion.layers, document.layers):
        remembered = old_layer.pixels.copy()
        remembered.flags.writeable = False
        document.former_indices[new_layer.uid] = remembered
    document.former_palette = document.palette
    document.former_save_bit_depth = document.save_bit_depth
    document.restore_indexed_on_save = restore_on_save
    _apply_conversion(document, conversion, "Convert to Truecolour")


def convert_to_indexed(
    document: Document,
    palette=None,
    *,
    description: str = "Convert to Indexed",
    **kwargs,
) -> tuple[str, ...]:
    """Reduce a truecolour document to palette indices.

    Raises `convert.ConversionRefused` without touching the document or the
    history stack if any pixel has no exact entry: the conversion is prepared
    in full before anything is swapped in, so a refusal costs nothing to undo.

    **Returns what this conversion announced**, which is not the same question
    as `document.former_renumbering_warning`. That memo always describes the
    *fallback*, so once each layer's pre-conversion indices are remembered it
    answers a question nobody asked: the round trip came home exact and there
    is nothing to report. A caller that wants to tell the user what just
    happened has to read this, not the memo.
    """
    from daubed.core import convert  # local: core.convert imports this module

    conversion = convert.to_indexed(document, palette, **kwargs)
    _apply_conversion(document, conversion, description)
    return conversion.warnings


def _apply_conversion(document: Document, conversion, description: str) -> None:
    replace_all_layers(
        document, conversion.layers, conversion.scalars, description=description
    )
    for message in conversion.warnings:
        # Deduped the same way the save path's colour-type warning is: a
        # session that converts back and forth repeatedly would otherwise
        # accumulate identical entries, a real defect that warning once had.
        if message not in document.warnings:
            document.warnings.append(message)


def _profile_scalars(
    document: Document, profile: ColorProfile | None, **changes
) -> DocumentScalars:
    """The document's scalars with `profile` as its tag and the colour chunks
    stripped from `source_ancillary`, `apply_geometry`'s `pHYs` shape.

    The strip is what makes a new tag stick: a `.daub` manifest with no
    profile key falls back to those chunks, and the PNG save's "verbatim when
    unchanged" rule compares against them, so a chunk left behind is a
    second, stale statement of the tag. Undo restores both, as one scalars
    bundle.
    """
    current = DocumentScalars.of(document)
    ancillary = current.source_ancillary
    if ancillary is not None:
        stripped = INVALIDATED_BY["colour space change"]
        ancillary = tuple((name, data) for name, data in ancillary if name not in stripped)
    return dataclasses.replace(
        current, source_ancillary=ancillary, color_profile=profile, **changes
    )


def _drop_tag_warning(document: Document, old: ColorProfile | None) -> None:
    """Take back what the open said about the tag the document no longer
    carries, so a later status message cannot repeat it. Warnings are what
    was said rather than document state, so an undo does not restore it."""
    said = color_profile.open_warnings(old)
    if said:
        document.warnings[:] = [w for w in document.warnings if w not in said]


def _record_scalars(
    document: Document, scalars: DocumentScalars, description: str
) -> StructuralItem:
    """Move the document scalars alone, no layer arriving or leaving."""
    item = StructuralItem(
        active_before=document.active_index,
        active_after=document.active_index,
        scalars_before=DocumentScalars.of(document),
        scalars_after=scalars,
        description=description,
    )
    item.apply(document, forward=True)
    return item


def assign_color_profile(
    document: Document,
    profile: ColorProfile | None,
    *,
    description: str = "Assign Color Profile",
) -> bool:
    """Declare which colour space the stored numbers are in, changing none.

    `profile` None is untagged. Returns False, recording nothing, when the
    document already carries exactly `profile`.
    """
    old = document.color_profile
    if profile == old:
        return False
    item = _record_scalars(document, _profile_scalars(document, profile), description)
    document.history.push(item)
    _drop_tag_warning(document, old)
    return True


def convert_to_srgb(
    document: Document, *, description: str = "Convert to sRGB"
) -> color_profile.SrgbConversion:
    """Convert the stored numbers from the document's profile to sRGB, so the
    colours look as they did under the tag, and leave it untagged (which every
    viewer reads as sRGB). One undo step restores pixels, palette, tag and
    chunks.

    Raises `color_profile.ProfileConversionRefused`, recording nothing, when
    `convert_unavailable` has a reason.

    **An indexed document converts its palette entries only.** Indices are
    authoritative and stay byte-identical; a gamut clip can merge two entries
    into one colour, and the count comes back as `collisions`.

    **A truecolour document converts every layer, and its `former_palette`
    too** when it has one: that palette describes the same numbers, and a
    pixel-by-pixel transform maps each converted pixel onto its converted
    entry, so Save Back as Indexed and Convert to Indexed still find every
    colour. The new layers get new uids, as `convert_to_rgba`'s do, since
    the thumbnail and display caches key on uid and revision; so
    `former_indices` gains an entry per new uid, without which a pixel would
    go back on the lowest index of its colour rather than the one it came in
    on.
    """
    profile = document.color_profile
    reason = color_profile.convert_unavailable(profile)
    if reason is not None:
        raise color_profile.ProfileConversionRefused(reason)
    _drop_tag_warning(document, profile)

    if document.kind is PixelKind.INDEX8:
        before = document.palette
        assert before is not None  # validate() guarantees it
        palette = color_profile.palette_to_srgb(before, profile)
        item = _record_scalars(
            document, _profile_scalars(document, None, palette=palette), description
        )
        document.history.push(item)
        return color_profile.SrgbConversion(
            indexed=True, collisions=color_profile.palette_collisions(before, palette)
        )

    from daubed.core import geom_ops  # local: geom_ops imports the history package

    layers = [
        geom_ops._replacement_layer(layer, color_profile.to_srgb(layer.pixels, profile))
        for layer in document.layers
    ]
    # Added to, never replaced: the old uids come back on Undo and still need
    # their hints, and a key for a layer not in the document is inert.
    if document.former_indices:
        for old_layer, new_layer in zip(document.layers, layers):
            remembered = document.former_indices.get(old_layer.uid)
            if remembered is not None:
                document.former_indices[new_layer.uid] = remembered
    former = document.former_palette
    converted_former = (
        None if former is None else color_profile.palette_to_srgb(former, profile)
    )
    structural = StructuralItem(
        removed=tuple(enumerate(document.layers)),
        inserted=tuple(enumerate(layers)),
        active_before=document.active_index,
        active_after=document.active_index,
        scalars_before=DocumentScalars.of(document),
        scalars_after=_profile_scalars(document, None),
        description=description,
    )
    structural.apply(document, forward=True)
    if former is None:
        document.history.push(structural)
        return color_profile.SrgbConversion(indexed=False, collisions=0)
    remembered = ParametricItem(
        field="former_palette",
        old=former,
        new=converted_former,
        description=description,
    )
    remembered.apply(document, forward=True)
    document.history.push(GroupItem((structural, remembered), description=description))
    return color_profile.SrgbConversion(
        indexed=False,
        collisions=color_profile.palette_collisions(former, converted_former),
    )


def reorder_palette(
    document: Document,
    order,
    *,
    description: str = "Sort Palette",
) -> tuple[str, ...]:
    """Permute the palette and renumber every pixel to match, in one item.

    Returns the messages the caller puts on the status bar, or `()` when the
    order is the identity and nothing was recorded. One `StructuralItem`, so
    one undo restores the palette and every index together: split into a
    palette edit plus per-layer snapshots it would take two presses, and the
    state in between would be a document whose pixels name colours its palette
    no longer holds.

    Warnings are returned rather than appended to `document.warnings` (the way
    a conversion's are), because the caller shows this one message directly.
    The dedupe a conversion needs is for a session converting back and forth
    accumulating identical entries; a sort reports a fresh consequence each
    time and the whole message is what the user is being told.
    """
    from daubed.core import palette_reorder  # local: mirrors core.convert above

    prepared = palette_reorder.reorder(document, order)
    if prepared is None:
        return ()
    replace_all_layers(
        document, prepared.layers, prepared.scalars, description=description
    )
    return prepared.warnings


def remap_palette(
    document: Document,
    prepared,
    *,
    description: str = "Remap Palette",
) -> tuple[str, ...]:
    """Record an already-prepared `palette_remap.Remap` as one item.

    One `StructuralItem` for the reason `reorder_palette` gives: one undo
    restores the palette and every index together. Unlike `reorder_palette`
    this takes the prepared object rather than preparing it, because the
    caller already has one from its own dry run and a dithered build is
    worth not paying twice. `prepared` must describe `document` as it is now.
    Warnings are returned rather than appended, as there.
    """
    if prepared is None:
        raise ValueError("a remap that changes nothing has nothing to record")
    replace_all_layers(
        document, prepared.layers, prepared.scalars, description=description
    )
    return prepared.warnings


def set_layer_field(
    document: Document,
    index: int,
    name: str,
    value,
    *,
    description: str | None = None,
    merge_into: ParametricItem | None = None,
) -> bool:
    """Returns whether anything changed, mirroring `Document.set_layer_field`.
    A no-op is not recorded.

    `merge_into` is an earlier item of the same gesture (a slider drag). When
    it is still the top undo item and names this layer and field, the change
    replaces it, keeping its `old`, so the whole drag undoes in one step. The
    recorded item is the new top, `document.history.undo_items()[-1]`. If the
    stack refuses the replacement (the top was just saved), a new item is
    pushed as usual.
    """
    document.check_index(index)
    layer = document.layers[index]
    old = getattr(layer, name)
    if not document.set_layer_field(index, name, value):
        return False
    history = document.history
    item = _field_item(layer, name, old, description)
    if (
        merge_into is not None
        and merge_into.layer_uid == layer.uid
        and merge_into.field == name
        and any(top is merge_into for top in history.undo_items()[-1:])
    ):
        merged = dataclasses.replace(item, old=merge_into.old)
        if history.replace_top(merged):
            return True
    history.push(item)
    return True


def _field_item(
    layer: Layer, name: str, old, description: str | None
) -> ParametricItem:
    """The item `set_layer_field` records, after the layer has changed."""
    return ParametricItem(
        field=name,
        old=old,
        new=getattr(layer, name),
        layer_uid=layer.uid,
        description=description or f"Change {name.replace('_', ' ')}",
    )


def set_group_field(
    document: Document,
    group_uid: int,
    name: str,
    value,
    *,
    merge_into: ParametricItem | None = None,
) -> bool:
    """Edit one frozen group descriptor, merging ticks only on the same field."""
    old = document.layer_groups
    at = next((i for i, group in enumerate(old) if group.uid == group_uid), None)
    if at is None:
        raise ValueError(f"unknown layer group {group_uid}")
    if name == "opacity":
        value = float(value)
    elif name == "name":
        value = str(value)
    elif name in ("visible", "locked"):
        value = bool(value)
    group = old[at].with_field(name, value)
    if group == old[at]:
        return False
    new = old[:at] + (group,) + old[at + 1:]
    check_tree(document.layers, new, document.kind)
    description = {
        "name": "Rename Layer Group",
        "visible": "Show Layer Group" if value else "Hide Layer Group",
        "locked": "Lock Layer Group" if value else "Unlock Layer Group",
        "opacity": "Layer Group Opacity",
        "blend_mode": "Layer Group Blend Mode",
    }[name]
    history = document.history
    # Undo ends the gesture. A new edit branches and discards redo via push().
    continuing = (
        isinstance(merge_into, ParametricItem)
        and not history.can_redo
        and merge_into.group_uid == group_uid
        and merge_into.group_field == name
        and any(top is merge_into for top in history.undo_items()[-1:])
    )
    # Earlier tree items guard the identity of the tuple, not just its value.
    if continuing and new == merge_into.old:
        new = merge_into.old
    document.set_document_field("layer_groups", new)
    item = ParametricItem(
        field="layer_groups", old=old, new=new, description=description,
        group_uid=group_uid, group_field=name,
    )
    if continuing:
        if new is merge_into.old:
            if history.drop_top():
                return True
        elif history.replace_top(dataclasses.replace(item, old=merge_into.old)):
            return True
    history.push(item)
    return True


def transform_layer(
    document: Document,
    index: int,
    transform: LayerTransform,
    *,
    description: str,
) -> bool:
    """Flip, turn or wrap one layer, recording a zero-storage item. Returns
    whether anything changed: a roll by whole canvases moves no cell, and is
    not recorded. A quarter turn of a non-square layer raises `ValueError`
    with nothing changed and nothing recorded."""
    document.check_index(index)
    if transform.is_identity(document.size):
        return False
    layer = document.layers[index]
    document.transform_layer(index, transform)
    document.history.push(
        LayerTransformItem(
            layer_uid=layer.uid,
            transform=transform,
            bounds=document.rect,
            description=description,
        )
    )
    return True


# ----------------------------------------------------------------------
# Bulk layer commands: the Layers panel's selection, one undo step
# ----------------------------------------------------------------------
# Model indices in any order; one index delegates to the single command, so a
# selection of one records exactly what it always has. No bulk `Document` mutator.

#: How `move_layers` moves: one step up or down, or to the top or bottom.
MOVE_DIRECTIONS = (1, -1, "top", "bottom")


def _bulk_indices(document: Document, indices: Sequence[int]) -> list[int]:
    """`indices` sorted bottom-first without repeats, every one checked before
    anything changes."""
    chosen = sorted(set(indices))
    if not chosen:
        raise ValueError("a layer command needs at least one layer")
    for index in chosen:
        document.check_index(index)
    return chosen


def _described(description: str | None) -> dict:
    """`description` for a single-layer command, or nothing so it keeps its own."""
    return {} if description is None else {"description": description}


def set_layers_field(
    document: Document,
    indices: Sequence[int],
    name: str,
    value,
    *,
    description: str | None = None,
    merge_into: HistoryItem | None = None,
) -> bool:
    """Set one field on every layer in `indices`, as one undo step. Returns
    whether anything changed; a layer already holding `value` is skipped, and
    a no-op is not recorded.

    One changed layer records a bare `ParametricItem`, exactly what
    `set_layer_field` records; two or more record a `GroupItem` of them.

    **`merge_into` over several layers merges by the union of uids**, not by
    an identical set, because the skip rule above means one drag can change
    different layers on different ticks (one member already at the first
    tick's value changes only from the second tick on). When `merge_into` is
    still the top undo item and every child sets `name`, each layer keeps its
    first-seen `old`, a layer first changed on a later tick joins with its
    value from before the gesture (which nothing in the gesture has moved),
    and the top is replaced in one step. `merge_into` may be a `GroupItem` or
    the bare `ParametricItem` a first tick that changed one layer left. The
    recorded item is the new top; if the stack refuses the replacement (the
    top was just saved), a new item is pushed.

    With one index and no `GroupItem` gesture this is `set_layer_field`, its
    `merge_into` rule included.
    """
    chosen = _bulk_indices(document, indices)
    if len(chosen) == 1 and not isinstance(merge_into, GroupItem):
        return set_layer_field(
            document,
            chosen[0],
            name,
            value,
            description=description,
            merge_into=merge_into,
        )

    changed = []
    for index in chosen:
        layer = document.layers[index]
        old = getattr(layer, name)
        if document.set_layer_field(index, name, value):
            changed.append(_field_item(layer, name, old, description))
    if not changed:
        return False

    history = document.history
    gesture = _field_gesture(history, merge_into, name)
    if gesture is not None:
        by_uid = {child.layer_uid: child for child in gesture}
        for item in changed:
            earlier = by_uid.get(item.layer_uid)
            by_uid[item.layer_uid] = (
                item if earlier is None else dataclasses.replace(item, old=earlier.old)
            )
        if history.replace_top(_field_step(list(by_uid.values()), name, description)):
            return True
    history.push(_field_step(changed, name, description))
    return True


def _field_gesture(
    history, merge_into: HistoryItem | None, name: str
) -> tuple[ParametricItem, ...] | None:
    """The layer-field items `merge_into` holds, if it is the top undo item
    and every one of them sets `name` on a layer; else None."""
    if merge_into is None or not any(
        top is merge_into for top in history.undo_items()[-1:]
    ):
        return None
    children = merge_into.items if isinstance(merge_into, GroupItem) else (merge_into,)
    if all(
        isinstance(child, ParametricItem)
        and child.field == name
        and child.layer_uid is not None
        for child in children
    ):
        return tuple(children)
    return None


def _field_step(
    items: list[ParametricItem], name: str, description: str | None
) -> HistoryItem:
    if len(items) == 1:
        return items[0]
    return GroupItem(
        tuple(items), description=description or f"Change {name.replace('_', ' ')}"
    )


def set_nodes_field(
    document: Document, nodes: Sequence[Node], name: str, value, *,
    description: str | None = None, merge_into: HistoryItem | None = None,
) -> bool:
    """One field edit over selected nodes, not over a group's contents.

    A selected ancestor covers its descendants. Pass Through has no leaf
    equivalent, so it changes just the selected groups. A mixed drag keeps
    the original group tuple and each leaf's first-seen value in one item.
    """
    edit = _TreeEdit(document)
    chosen = set(edit.select(nodes))
    indices = [i for i, layer in enumerate(document.layers) if layer.uid in chosen]
    if name == "blend_mode" and value is None:
        indices = []
    groups = document.layer_groups
    group_uids = [group.uid for group in groups if group.uid in chosen]
    if not group_uids:
        return bool(indices) and set_layers_field(
            document, indices, name, value, description=description, merge_into=merge_into,
        )
    if len(group_uids) == 1 and not indices:
        return set_group_field(document, group_uids[0], name, value, merge_into=merge_into)

    history = document.history
    gesture = ()
    if merge_into is not None and history.undo_items()[-1:] and not history.can_redo:
        if history.undo_items()[-1] is merge_into:
            children = merge_into.items if isinstance(merge_into, GroupItem) else (merge_into,)
            if all(isinstance(child, ParametricItem) and (
                child.group_field == name if child.field == "layer_groups"
                else child.field == name and child.layer_uid in chosen
            ) for child in children):
                gesture = children
    earlier = {child.layer_uid: child for child in gesture}
    changed = []
    new = tuple(group.with_field(name, value) if group.uid in chosen else group for group in groups)
    if new != groups:
        check_tree(document.layers, new, document.kind)
        first = earlier.get(None)
        if first is not None and new == first.old:
            new = first.old
        document.set_document_field("layer_groups", new)
        changed.append(ParametricItem(
            field="layer_groups", old=groups, new=new, group_field=name,
            description=description or f"Change layer group {name.replace('_', ' ')}",
        ))
    for index in indices:
        layer = document.layers[index]
        old = getattr(layer, name)
        if document.set_layer_field(index, name, value):
            changed.append(_field_item(layer, name, old, description))
    if not changed:
        return False
    if gesture:
        merged = earlier.copy()
        for item in changed:
            first = earlier.get(item.layer_uid)
            merged[item.layer_uid] = (
                item if first is None else dataclasses.replace(item, old=first.old)
            )
        if history.replace_top(_field_step(list(merged.values()), name, description)):
            return True
    history.push(_field_step(changed, name, description))
    return True


def _layer_nodes(document: Document, indices: Sequence[int]) -> list[Node]:
    return [("layer", document.layers[index].uid) for index in indices]


def remove_layers(
    document: Document, indices: Sequence[int], *, description: str | None = None
) -> list[Layer]:
    """Delete every layer in `indices` as one step, returning them bottom-first.

    Raises `ValueError`, with nothing changed, if that would remove every
    layer. Afterwards the active layer is the same one if it survives;
    otherwise it is the survivor now at the lowest removed index, clamped to
    the top, which is what deleting the active layer alone does.
    """
    chosen = _bulk_indices(document, indices)
    if document.layer_groups:
        return remove_nodes(
            document,
            _layer_nodes(document, chosen),
            description=description or ("Delete Layer" if len(chosen) == 1 else "Delete Layers"),
        )
    if len(chosen) == 1:
        return [remove_layer(document, chosen[0], **_described(description))]
    if len(chosen) >= len(document.layers):
        raise ValueError("cannot remove every layer in a document")

    active_before = document.active_index
    remaining = len(document.layers) - len(chosen)
    if active_before in chosen:
        active_after = min(chosen[0], remaining - 1)
    else:
        active_after = active_before - sum(index < active_before for index in chosen)
    removed = tuple((index, document.layers[index]) for index in chosen)
    item = StructuralItem(
        removed=removed,
        active_before=active_before,
        active_after=active_after,
        description=description or "Delete Layers",
    )
    item.apply(document, forward=True)
    document.history.push(item)
    document.validate()
    return [layer for _, layer in removed]


def merge_layers(
    document: Document, indices: Sequence[int], *, description: str = "Merge Layers"
) -> Layer:
    """Merge every layer in `indices` into one, in the top member's place, as
    one undo step. Returns the merged layer, which becomes active.

    Raises `layer_merge.MergeRefused`, with nothing changed, for an empty
    selection of contributors, a backdrop-dependent member blend, an
    overlapping layer that would be reordered, or a blend mode that would
    magnify the merged truecolour block's 8-bit rounding past two
    premultiplied steps. A Normal stack can still move by up to two. Fewer
    than two distinct indices raises plain `ValueError`.
    Undo puts back the original `Layer` objects, hidden ones included.
    """
    chosen = _bulk_indices(document, indices)
    if reason := layer_merge.merge_refusal(document, chosen):
        raise layer_merge.MergeRefused(reason)
    merged = layer_merge.merged_layer(document, chosen)
    slot = layer_merge.merged_slot(chosen)
    item = StructuralItem(
        removed=tuple((index, document.layers[index]) for index in chosen),
        inserted=((slot, merged),),
        active_before=document.active_index,
        active_after=slot,
        description=description,
    )
    item.apply(document, forward=True)
    document.history.push(item)
    document.validate()
    return merged


def duplicate_layers(
    document: Document, indices: Sequence[int], *, description: str | None = None
) -> list[int]:
    """Copy every layer in `indices` directly above its own source, as one
    step. Returns the copies' uids, bottom-first.

    The active layer afterwards is the active layer's copy, or the topmost
    copy if the active layer was not among them (a single duplicate makes its
    copy active). The stored copies are the very objects inserted, for the
    reason `duplicate_layer` gives: a fresh `duplicate()` on redo would mint
    uids no other item can find.
    """
    chosen = _bulk_indices(document, indices)
    if document.layer_groups:
        return [
            uid
            for _, uid in duplicate_nodes(
                document,
                _layer_nodes(document, chosen),
                description=description
                or ("Duplicate Layer" if len(chosen) == 1 else "Duplicate Layers"),
            )
        ]
    if len(chosen) == 1:
        at = duplicate_layer(document, chosen[0], **_described(description))
        return [document.layers[at].uid]

    active_before = document.active_index
    # Each copy lands one above its source, shifted up by the copies below it.
    inserted = tuple(
        (source + offset + 1, document.layers[source].duplicate())
        for offset, source in enumerate(chosen)
    )
    active_after = next(
        (at for (at, _), source in zip(inserted, chosen) if source == active_before),
        inserted[-1][0],
    )
    item = StructuralItem(
        inserted=inserted,
        active_before=active_before,
        active_after=active_after,
        description=description or "Duplicate Layers",
    )
    item.apply(document, forward=True)
    document.history.push(item)
    document.validate()
    return [copy.uid for _, copy in inserted]


def moved_layer_order(count: int, indices: Sequence[int], to) -> list[int]:
    """The old indices of a `count`-layer stack in the order `move_layers`
    leaves them, bottom-first. A query, so a caller can grey a command that
    would move nothing.

    `to` is one of `MOVE_DIRECTIONS`. A step walks the members from the
    leading edge: a member moves one place unless it is already at the end or
    the place ahead holds a member that could not move, so a block pressed
    against the end stays put and never reorders itself. Top and bottom keep
    the members' relative order.
    """
    if to not in MOVE_DIRECTIONS:
        raise ValueError(f"cannot move layers by {to!r}: use one of {MOVE_DIRECTIONS}")
    chosen = set(indices)
    others = [index for index in range(count) if index not in chosen]
    if to == "top":
        return others + sorted(chosen)
    if to == "bottom":
        return sorted(chosen) + others
    target: dict[int, int] = {}
    for index in sorted(chosen, reverse=to == 1):
        ahead = index + to
        blocked = not 0 <= ahead < count or target.get(ahead) == ahead
        target[index] = index if blocked else ahead
    order: list[int | None] = [None] * count
    for index, at in target.items():
        order[at] = index
    rest = iter(others)
    return [next(rest) if index is None else index for index in order]


def move_layers(
    document: Document,
    indices: Sequence[int],
    to,
    *,
    description: str | None = None,
) -> bool:
    """Raise or lower every layer in `indices` one place, or move them to the
    top or bottom, as one step (`moved_layer_order` has the rule). Returns
    whether anything moved: nothing is recorded otherwise, as `move_layer`
    records nothing for a no-op. The active layer stays the same layer.

    Only the members that change place are recorded. The other layers keep
    their relative order under every direction, so removing the movers and
    reinserting them at their new indices rebuilds the whole new order.
    """
    chosen = _bulk_indices(document, indices)
    if document.layer_groups:
        return move_nodes(
            document,
            _layer_nodes(document, chosen),
            to,
            description=description or ("Reorder Layer" if len(chosen) == 1 else "Reorder Layers"),
        )
    count = len(document.layers)
    order = moved_layer_order(count, chosen, to)
    if len(chosen) == 1:
        index = chosen[0]
        return move_layer(
            document, index, order.index(index), **_described(description)
        )
    if order == list(range(count)):
        return False

    new_index = {old: new for new, old in enumerate(order)}
    movers = [index for index in chosen if new_index[index] != index]
    layers = document.layers
    item = StructuralItem(
        removed=tuple((index, layers[index]) for index in movers),
        inserted=tuple((new_index[index], layers[index]) for index in movers),
        active_before=document.active_index,
        active_after=new_index[document.active_index],
        description=description or "Reorder Layers",
    )
    item.apply(document, forward=True)
    document.history.push(item)
    document.validate()
    return True


def transform_layers(
    document: Document,
    indices: Sequence[int],
    transform: LayerTransform,
    *,
    description: str,
) -> bool:
    """Flip, turn or wrap every layer in `indices` as one step: a `GroupItem`
    of `LayerTransformItem`s. Returns whether anything changed; a roll by
    whole canvases is not recorded. A quarter turn of a non-square canvas
    raises `ValueError` with nothing changed, since every layer shares the one
    canvas and the first refuses before any moves.

    Refusing a locked or hidden member is the caller's question, as it is for
    `transform_layer`.
    """
    chosen = _bulk_indices(document, indices)
    if len(chosen) == 1:
        return transform_layer(document, chosen[0], transform, description=description)
    if transform.is_identity(document.size):
        return False
    bounds = document.rect
    item = GroupItem(
        tuple(
            LayerTransformItem(
                layer_uid=document.layers[index].uid,
                transform=transform,
                bounds=bounds,
                description=description,
            )
            for index in chosen
        ),
        description=description,
    )
    item.apply(document, forward=True)
    document.history.push(item)
    return True


def set_palette(document, palette, *, description: str = "Recolour Palette") -> bool:
    """Replace the document's palette, recording the old *reference*.

    Zero storage despite replacing a whole colour table: `Palette` is frozen
    and value-immutable, so an edit hands back a different object and the old
    one cannot have changed behind undo's back.

    **A longer palette can need a wider save depth**, since a PNG caps the
    palette at 2**depth entries. That promotion is recorded here, in the same
    item as the palette: left to the next save it would be unrecorded, so an
    undo would put the short palette back on a file that stays widened, and
    until that save the document fails `validate()`. The palette's length is
    compared first so a same-length recolour never scans the pixels.
    """
    old = document.palette
    if (
        document.kind is PixelKind.INDEX8
        and old is not None
        and palette is not None
        and len(palette) > len(old)
    ):
        needed = depth_for(document.max_index_in_use(), len(palette))
        if needed > document.save_bit_depth:
            before = DocumentScalars.of(document)
            item = StructuralItem(
                active_before=document.active_index,
                active_after=document.active_index,
                scalars_before=before,
                scalars_after=dataclasses.replace(
                    before, palette=palette, save_bit_depth=needed
                ),
                description=description,
            )
            item.apply(document, forward=True)
            document.history.push(item)
            document.validate()
            return True
    if not document.set_document_field("palette", palette):
        return False
    document.history.push(
        ParametricItem(
            field="palette", old=old, new=palette, description=description
        )
    )
    return True


def set_selection(
    document,
    selection,
    *,
    description: str = "Select",
    merge_into: ParametricItem | None = None,
) -> bool:
    """Replace the document's selection, recording the old *reference*.

    The palette's arrangement exactly: `Selection` is frozen and
    value-immutable, so an edit hands back a different object and the old one
    cannot have changed behind undo's back. `None` is a legitimate value here
    and means no selection, which is how Deselect is recorded.

    `merge_into` is `set_layer_field`'s: an earlier selection item of the same
    gesture (a Wand click being re-tuned). When it is still the top undo item,
    the change replaces it and keeps its `old`, so the click and every re-tune
    undo in one step, and the recorded item is the new top. **A merge that
    lands back on that `old` drops the item instead**, since an undo step that
    changes nothing is not worth a row; the previous item is the top then. If
    the stack refuses either (the top was just saved), a new item is pushed as
    usual. Returns whether the document changed.
    """
    old = document.selection
    if not document.set_document_field("selection", selection):
        return False
    history = document.history
    item = ParametricItem(
        field="selection", old=old, new=selection, description=description
    )
    if (
        merge_into is not None
        and merge_into.field == "selection"
        and any(top is merge_into for top in history.undo_items()[-1:])
    ):
        merged = dataclasses.replace(item, old=merge_into.old)
        if merged.old == merged.new:
            if history.drop_top():
                return True
        elif history.replace_top(merged):
            return True
    history.push(item)
    return True


def set_offsets(document, offsets, *, description: str = "Set Offsets") -> bool:
    """Replace the document's sprite offsets, recording the old value.

    `set_palette`'s arrangement with a smaller value: `Point` is a frozen
    dataclass, so the old reference is a complete record of the old offset.
    `None` is legitimate and means the file carried no offset at all, which is
    a different state from an offset of (0, 0): the save path writes a `grAb`
    chunk for the second and none for the first.
    """
    old = document.offsets
    if not document.set_document_field("offsets", offsets):
        return False
    document.history.push(
        ParametricItem(
            field="offsets", old=old, new=offsets, description=description
        )
    )
    return True


def set_loop_count(
    document, loop_count: int, *, description: str = "Loop Count"
) -> bool:
    """Replace the document's loop count, recording the old value.

    `set_offsets`' shape: an int is its own complete record, and the old value
    may be None (a document that never stated one), which undo puts back
    rather than turning into 0. Raises ValueError outside 0 to
    `MAX_LOOP_COUNT`, since no animated format could save such a count.
    """
    if not 0 <= loop_count <= MAX_LOOP_COUNT:
        raise ValueError(f"loop count {loop_count} is outside 0 to {MAX_LOOP_COUNT}")
    old = document.loop_count
    if not document.set_document_field("loop_count", loop_count):
        return False
    document.history.push(
        ParametricItem(
            field="loop_count", old=old, new=loop_count, description=description
        )
    )
    return True


def record_snapshot(
    document: Document, before: Layer, index: int, *, description: str
) -> None:
    """Record a pixel edit that has already been made to `document.layers[index]`.

    `before` is the `clone_content()` taken before the edit started. The
    "after" clone is taken here, so a tool records one item for a whole stroke
    rather than one per segment.
    """
    document.check_index(index)
    layer = document.layers[index]
    document.history.push(
        SnapshotItem(
            layer_uid=layer.uid,
            before=before,
            after=layer.clone_content(),
            description=description,
        )
    )


def record_snapshots(
    document: Document,
    befores: Sequence[tuple[int, Layer]],
    *,
    description: str,
) -> None:
    """Record a pixel edit already made to several layers, as **one** step.

    `befores` pairs each edited layer's index with the `clone_content()` taken
    before the edit; the "after" clones are taken here, as `record_snapshot`
    does. One item, so one undo press restores every layer: a snapshot per
    layer would take as many presses as there are layers.
    """
    snapshots = []
    for index, before in befores:
        document.check_index(index)
        layer = document.layers[index]
        if before.uid != layer.uid:
            raise ValueError(
                f"the snapshot for index {index} is of layer uid {before.uid}, "
                f"but that index holds uid {layer.uid}"
            )
        snapshots.append(
            SnapshotItem(
                layer_uid=layer.uid,
                before=before,
                after=layer.clone_content(),
                description=description,
            )
        )
    document.history.push(
        MultiSnapshotItem(items=tuple(snapshots), description=description)
    )


def commit_pixel_rects(
    document: Document,
    patches: Sequence[tuple[int, Rect, np.ndarray]],
    *,
    description: str,
    checkpoint: Callable[[bool], None],
) -> None:
    """Publish prepared pixel patches as one undo item, without a partial edit.

    Validate all destinations and build both snapshots before any live write.
    `checkpoint` may cancel during preparation and just before publication
    (its argument is true at the final checkpoint). Updates do not yield.
    """
    if not patches:
        return
    prepared = []
    seen = set()
    for index, rect, pixels in patches:
        document.check_index(index)
        layer = document.layers[index]
        if layer.uid in seen or rect.is_empty or rect.intersect(document.rect) != rect:
            raise ValueError("pixel patches require distinct layers and in-bounds rects")
        seen.add(layer.uid)
        destination = layer.pixels[rect.slices()]
        if pixels.shape != destination.shape or pixels.dtype != destination.dtype:
            raise ValueError("pixel patch does not match the shape and dtype of its destination")
        if not destination.flags.writeable:
            raise ValueError("pixel patch destination is not writable")
        prepared.append((layer, rect, destination, pixels))

    snapshots = []
    for layer, rect, _destination, pixels in prepared:
        checkpoint(False)
        before = layer.clone_content()
        checkpoint(False)
        after = layer.clone_content()
        after.pixels[rect.slices()] = pixels
        snapshots.append(SnapshotItem(layer.uid, before, after, description))
    item = (snapshots[0] if len(snapshots) == 1 else
            MultiSnapshotItem(tuple(snapshots), description))
    checkpoint(True)
    for (layer, rect, destination, _pixels), snapshot in zip(prepared, snapshots):
        destination[...] = snapshot.after.pixels[rect.slices()]
        layer.touch(rect)
    document.touch()
    document.history.push(item)


def record_snapshot_and_selection(
    document: Document,
    before: Layer,
    index: int,
    selection,
    *,
    description: str,
) -> None:
    """Record a pixel edit and a selection move as **one** step.

    What moving a selected region is: the pixels land somewhere else and the
    selection goes with them. Recorded as two items it would take two undo
    presses for one gesture, and the second press would appear to do nothing:
    the failure `move_layer` already declines to create by returning early
    rather than recording a no-op.

    A separate function rather than an optional argument on `record_snapshot`,
    because `None` is a real selection value meaning "nothing selected". A
    "not given" sentinel would be one `is` comparison away from silently
    deselecting on every stroke.

    The selection is set here rather than by the caller, so a pixel edit that
    moves one cannot reach `Document` without the recording that reverses it.
    """
    document.check_index(index)
    layer = document.layers[index]
    old_selection = document.selection
    document.set_document_field("selection", selection)
    document.history.push(
        SnapshotItem(
            layer_uid=layer.uid,
            before=before,
            after=layer.clone_content(),
            description=description,
            scalars=(("selection", old_selection, selection),),
        )
    )


def _prefers_diff_tier(layer_bytes: int, diff_bytes: int) -> bool:
    """Whether a `PixelDiffItem` of `diff_bytes` beats a `SnapshotItem` of a
    layer that size.

    A snapshot stores two full layer copies (`before` and `after`), so its
    cost is `2 * layer_bytes`, spelled out here rather than folded into a
    pre-simplified `diff_bytes < layer_bytes` form: computing it as one copy
    would silently make the gate twice as strict and reject diffs that
    should be accepted. A tie is not a win: the comparison is strict `<`, so
    equal costs fall back to the snapshot.
    """
    snapshot_bytes = 2 * layer_bytes
    return diff_bytes * 2 < snapshot_bytes


def record_pixel_edit(
    document: Document, scratch: CloneScratch | TileScratch, index: int, *, description: str
) -> None:
    """Record a pixel edit already made to `document.layers[index]`, choosing
    between a `PixelDiffItem` and a `SnapshotItem` fallback.

    The size tier was already decided when `scratch` was opened (`open_scratch`
    picks `CloneScratch` or `TileScratch` by the layer's press-time size). A
    `CloneScratch` always becomes a `SnapshotItem`: below that gate this stays
    byte-identical to the snapshot-only path that already ships, using the
    whole-layer clone the scratch already holds. A `TileScratch` additionally
    runs the release-time gate in `_prefers_diff_tier`, comparing the diff it
    would build against `SnapshotItem`'s combined before-and-after cost, and
    falls back to a reconstructed whole-layer snapshot when the gate rejects it
    or a no-op when nothing noted ever actually changed.
    """
    document.check_index(index)
    layer = document.layers[index]

    if isinstance(scratch, TileScratch):
        result = scratch.build(layer)
        if result is None:
            return
        bounds, packed, stored = result
        diff_item = PixelDiffItem(
            layer_uid=layer.uid,
            bounds=bounds,
            packed=packed,
            stored=stored,
            description=description,
        )
        if _prefers_diff_tier(layer.pixels.nbytes, diff_item.nbytes):
            document.history.push(diff_item)
            return
        # The gate rejected the diff: only the noted tiles are in hand, not a
        # whole "before" clone, so reconstruct one. One clone plus writing the
        # noted tiles back over it is cheaper than the two clones the small
        # tier takes, and this is reached only when a near-total-canvas edit
        # makes the diff not worth it.
        before = layer.clone_content()
        scratch.restore(before)
        document.history.push(
            SnapshotItem(
                layer_uid=layer.uid,
                before=before,
                after=layer.clone_content(),
                description=description,
            )
        )
        return

    # CloneScratch: below the size gate, always a snapshot.
    document.history.push(
        SnapshotItem(
            layer_uid=layer.uid,
            before=scratch.before,
            after=layer.clone_content(),
            description=description,
        )
    )


def record_pixel_diff(
    document: Document,
    bounds: Rect,
    packed: np.ndarray | None,
    stored: np.ndarray,
    index: int,
    *,
    description: str,
    merge_into: PixelDiffItem | None = None,
) -> None:
    """Record a pixel edit already made to `document.layers[index]`, given the
    diff's own bounds, mask and original pixels rather than a scratch.

    For a caller that already knows exactly which pixels changed, unlike a
    stroke tool built up from many small dabs. `record_pixel_edit` exists to
    turn an incremental `note()`/`window()` capture into a diff after the fact
    and to weigh that diff against a `SnapshotItem` fallback; a caller that
    can hand over `bounds`, `packed` and `stored` directly has nothing left
    for either step to decide, so it pushes a `PixelDiffItem` straight away.

    `merge_into` is the top item, to be replaced by this one (a re-tuned
    Fill). **A refused merge raises `HistoryError` rather than pushing**:
    `stored` was measured against the base that item undoes to, and pushed
    instead it would undo to that base rather than to the state below it.
    The caller asks `history.can_replace_top` before computing.
    """
    document.check_index(index)
    layer = document.layers[index]
    history = document.history
    item = PixelDiffItem(
        layer_uid=layer.uid,
        bounds=bounds,
        packed=packed,
        stored=stored,
        description=description,
    )
    if merge_into is None:
        history.push(item)
        return
    on_top = any(top is merge_into for top in history.undo_items()[-1:])
    if not on_top or not history.replace_top(item):
        raise HistoryError("cannot merge a pixel diff: its item is not a replaceable top")


def drop_item(document: Document, item) -> bool:
    """Discard `item` without applying it, when it is the top undo item (by
    identity) and the stack allows it, for a gesture re-run back to where it
    began. Returns whether it was dropped."""
    history = document.history
    on_top = any(top is item for top in history.undo_items()[-1:])
    return on_top and history.drop_top()
