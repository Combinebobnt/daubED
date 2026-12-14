"""Queries over a flat, bottom-first pixel stack and its group side table.

Each group occupies one non-empty run. Its parent links and the layer order
therefore determine sibling order without a second, mutable tree to keep in
sync. Render and panel queries share that order, but independently decide
what to omit: hidden groups for rendering, collapsed members for the panel.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from daubed.core.layer import BlendMode, Layer, PixelKind

MAX_GROUP_DEPTH = 8


@dataclass(frozen=True)
class LayerGroup:
    """A group descriptor; use `layer.next_uid()` for a new group."""

    uid: int
    name: str
    parent: int | None = None
    visible: bool = True
    locked: bool = False
    opacity: float = 1.0
    blend_mode: BlendMode | None = None  # None means Pass Through.

    def with_field(self, name: str, value) -> LayerGroup:
        """Replace a display/editing field, leaving the tree shape intact."""
        if name not in ("name", "visible", "locked", "opacity", "blend_mode"):
            raise KeyError(f"{name!r} is not a settable field of LayerGroup")
        return replace(self, **{name: value})


@dataclass(frozen=True)
class GroupNode:
    """A group whose children require their own compositing pass."""

    group: LayerGroup
    children: tuple[Layer | GroupNode, ...]


@dataclass(frozen=True)
class Row:
    kind: Literal["layer", "group"]
    uid: int
    depth: int


def check_tree(
    layers: Sequence[Layer], groups: Sequence[LayerGroup], kind: PixelKind
) -> None:
    """Raise ValueError on an invalid parent link, group field or run."""
    by_uid = {group.uid: group for group in groups}
    if len(by_uid) != len(groups):
        raise ValueError("duplicate layer group uid")
    for group in groups:
        if group.parent is not None and group.parent not in by_uid:
            raise ValueError(f"layer group {group.name!r} has an unknown parent")
        if not 0.0 <= group.opacity <= 1.0:
            raise ValueError(f"layer group {group.name!r} has opacity outside 0..1")
        if group.blend_mode is not None and not isinstance(group.blend_mode, BlendMode):
            raise ValueError(f"layer group {group.name!r} has an invalid blend mode")
        if kind is PixelKind.INDEX8 and (group.opacity != 1.0 or group.blend_mode is not None):
            raise ValueError(
                f"indexed layer group {group.name!r} must be Pass Through at opacity 1"
            )

    paths = {}
    for group in groups:
        path = []
        seen = set()
        uid = group.uid
        while uid is not None:
            if uid in seen:
                raise ValueError(f"layer group {group.name!r} is in a parent cycle")
            seen.add(uid)
            path.append(uid)
            uid = by_uid[uid].parent
        if len(path) > MAX_GROUP_DEPTH:
            raise ValueError(f"layer group {group.name!r} exceeds depth {MAX_GROUP_DEPTH}")
        paths[group.uid] = path

    last = {}
    for index, layer in enumerate(layers):
        if layer.uid in by_uid:
            raise ValueError(f"layer {layer.name!r} shares a uid with a layer group")
        if layer.group_uid is None:
            continue
        if layer.group_uid not in by_uid:
            raise ValueError(f"layer {layer.name!r} has an unknown layer group")
        for uid in paths[layer.group_uid]:
            if last.get(uid, index - 1) != index - 1:
                raise ValueError(f"layer group {by_uid[uid].name!r} is not contiguous")
            last[uid] = index
    for group in groups:
        if group.uid not in last:
            raise ValueError(f"layer group {group.name!r} is empty")


def _ancestors(by_uid: dict[int, LayerGroup], uid: int | None) -> Iterator[LayerGroup]:
    while uid is not None:
        group = by_uid[uid]
        yield group
        uid = group.parent


def ancestors(groups: Sequence[LayerGroup], uid: int | None) -> tuple[LayerGroup, ...]:
    """From group `uid` (inclusive) to the root, nearest group first."""
    if uid is None:
        return ()
    return tuple(_ancestors({group.uid: group for group in groups}, uid))


def span(
    layers: Sequence[Layer], groups: Sequence[LayerGroup], uid: int
) -> tuple[int, int]:
    """The half-open run `[lo, hi)` of a group's descendant layers."""
    by_uid = {group.uid: group for group in groups}
    lo = None
    hi = 0
    for index, layer in enumerate(layers):
        if any(group.uid == uid for group in _ancestors(by_uid, layer.group_uid)):
            if lo is None:
                lo = index
            hi = index + 1
        elif lo is not None:
            break
    if lo is None:
        raise ValueError(f"layer group {uid} has no run")
    return lo, hi


def effectively_visible(document, layer: Layer) -> bool:
    """Whether the layer and every ancestor group have their eye on."""
    return layer.visible and all(
        group.visible for group in ancestors(document.layer_groups, layer.group_uid)
    )


def compositing_context_start(document, layer: Layer) -> int:
    """Bottom index of the nearest isolated group, or of the whole stack."""
    for group in ancestors(document.layer_groups, layer.group_uid):
        if group.blend_mode is not None:
            return span(document.layers, document.layer_groups, group.uid)[0]
    return 0


def effectively_locked(document, layer: Layer) -> bool:
    """Whether the layer or any ancestor group locks its pixels."""
    return layer.locked or any(
        group.locked for group in ancestors(document.layer_groups, layer.group_uid)
    )


def first_blocking_group(document, layer: Layer, *, locked_only: bool = False) -> LayerGroup | None:
    """The nearest group blocking edits (optionally ignoring visibility)."""
    return next((
        group for group in ancestors(document.layer_groups, layer.group_uid)
        if group.locked or (not locked_only and not group.visible)
    ), None)


def active_group(document) -> LayerGroup | None:
    """The selected group, or None when its view-state uid is stale."""
    uid = document.active_group
    if uid is None or not 0 <= document.active_index < len(document.layers):
        return None
    return next((
        group for group in ancestors(document.layer_groups, document.active_layer.group_uid)
        if group.uid == uid
    ), None)


def insertion_group(
    document, index: int, *, below: bool = False, use_active_group: bool = True
) -> int | None:
    """The parent for a layer about to be inserted at the flat list slot `index`.

    By default the anchor is the layer immediately below the slot. When
    inserting below a named anchor, set `below=True` to use the layer above
    it instead. A default insertion above the active group's representative
    joins that group; explicit anchors set `use_active_group=False`.
    """
    if not 0 <= index <= len(document.layers):
        raise IndexError(f"layer insertion index {index} outside 0..{len(document.layers)}")
    if use_active_group and not below and index == document.active_index + 1:
        group = active_group(document)
        if group is not None:
            return group.uid
    anchor = index if below else index - 1
    return document.layers[anchor].group_uid if 0 <= anchor < len(document.layers) else None


def _siblings(
    layers: Sequence[Layer], groups: Sequence[LayerGroup]
) -> dict[int | None, list[Layer | LayerGroup]]:
    """Immediate children by parent, bottom first (None is the root)."""
    by_uid = {group.uid: group for group in groups}
    children: dict[int | None, list[Layer | LayerGroup]] = {None: []}

    def place_group(uid: int | None) -> None:
        if uid is not None and uid not in children:
            group = by_uid[uid]
            place_group(group.parent)
            children[group.parent].append(group)
            children[uid] = []

    for layer in layers:
        # The first layer in a run fixes that group's place among siblings.
        place_group(layer.group_uid)
        children[layer.group_uid].append(layer)
    return children


def compile_stack(
    layers: Sequence[Layer], groups: Sequence[LayerGroup] = ()
) -> tuple[Layer | GroupNode, ...]:
    """Bottom-first render nodes from a valid tree. Layer visibility stays local."""
    if not groups:
        return tuple(layers)
    children = _siblings(layers, groups)

    def compile_children(uid: int | None) -> Iterator[Layer | GroupNode]:
        for member in children[uid]:
            if isinstance(member, Layer):
                yield member
            elif member.visible:
                if member.blend_mode is None and member.opacity == 1.0:
                    yield from compile_children(member.uid)
                else:
                    yield GroupNode(member, tuple(compile_children(member.uid)))

    return tuple(compile_children(None))


def display_rows(document) -> list[Row]:
    """Top-first panel rows with depths, omitting collapsed descendants."""
    children = _siblings(document.layers, document.layer_groups)

    def rows(uid: int | None, depth: int) -> Iterator[Row]:
        for member in reversed(children[uid]):
            if isinstance(member, Layer):
                yield Row("layer", member.uid, depth)
            else:
                yield Row("group", member.uid, depth)
                if member.uid not in document.collapsed_groups:
                    yield from rows(member.uid, depth + 1)

    return list(rows(None, 0))
