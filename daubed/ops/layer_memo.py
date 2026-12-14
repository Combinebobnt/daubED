"""A one-slot memo per layer, keyed on what a derived value was counted from.

Match Colours and Shift to Target measure a layer on every slider tick, and
a cold count of a 5000-square layer takes most of a second. Each caller
passes its **own** `WeakKeyDictionary`: two kinds of value sharing one dict
would evict each other on every tick, and could hand one kind back as the
other where their keys have the same shape.
"""

from __future__ import annotations


def memoised(memo, layer, key, compute):
    """`compute()`, or its earlier result for `layer` in `memo` if every part
    of `key` is the same object or value as then."""
    cached = memo.get(layer)
    if cached is not None and len(cached[0]) == len(key) and all(
        old is new or old == new for old, new in zip(cached[0], key)
    ):
        return cached[1]
    value = compute()
    memo[layer] = (key, value)
    return value


class Same:
    """A memo key part equal only to a part wrapping the very same object."""

    __slots__ = ("obj",)

    def __init__(self, obj) -> None:
        self.obj = obj

    def __eq__(self, other) -> bool:
        return isinstance(other, Same) and other.obj is self.obj

    __hash__ = None


def truecolour_key(document) -> tuple:
    """The key for a value counted from the active layer within the
    selection. The selection is compared by identity: it is immutable and
    replaced on change."""
    return (document.active_layer.revision, Same(document.selection))


def indexed_key(document) -> tuple:
    """The key for a value counted from every layer through the palette.
    Uids, never the layers: a value holding its own weak key would pin it."""
    return (tuple((layer.uid, layer.revision) for layer in document.layers), Same(document.palette))


__all__ = ["Same", "indexed_key", "memoised", "truecolour_key"]
