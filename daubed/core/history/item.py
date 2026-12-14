"""What every history item has in common: the two-direction `apply`, a cost in
bytes, and a label the Edit menu can read.

**One method for both directions, not `undo()` and `redo()`.** An item that
implements the two separately has two chances to disagree about what it
reversed, and nothing catches the disagreement except a user noticing their
pixels did not come back. `apply(document, *, forward=...)` makes the pair one
piece of code read in two directions, which is also the shape the pixel-diff
tier's apply-and-swap needs.

**Every item resolves its target by `uid`, never by index.** A layer's index
changes the moment anything is reordered, added or deleted; its uid does not.
An index-based item passes every test that does not reorder between recording
and undoing, and is wrong in exactly the case a user hits by accident.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document
    from daubed.core.geometry import Rect
    from daubed.core.layer import Layer


@dataclass(frozen=True)
class StructuralDamage:
    """What applying a structural item changed: exactly these layers arrived
    in the stack (at their current indices) and these left it, and nothing
    else about the document moved.

    A claim about the list only. Whether the change shows on screen is a
    separate question, `Layer.is_invisible`, and only a caller that has
    asked it of every layer here may spare the canvas a recomposite. A moved
    layer appears in both.
    """

    arrived: tuple[Layer, ...]
    left: tuple[Layer, ...]


@dataclass(frozen=True)
class FieldDamage:
    """What applying a display-field item changed: one scalar field (opacity,
    blend mode, visibility) of the layer `uid`, and no pixel of any layer.

    The display can then differ only where that layer has coverage, since a
    layer whose alpha is 0 at a pixel leaves every blend mode's result there
    unchanged whatever its opacity, mode or visibility. The claim names no
    rect: the compositor finds the layer's coverage itself.
    """

    uid: int


@dataclass(frozen=True)
class FieldsDamage:
    """A `FieldDamage` for each of several distinct layers at once: what a
    group of display-field items claims, such as one Opacity drag tick over
    several selected layers.

    Its own type rather than a tuple of claims, because a two-element tuple
    would read as the `(layer uid, rect)` pixel claim. Each uid's change is
    one field step on that layer, so a caller acknowledges each layer as it
    would a lone `FieldDamage`.
    """

    uids: tuple[int, ...]


class HistoryError(Exception):
    """A history item could not be applied to the document it was handed.

    Always a programming error rather than something a user can provoke: an
    item whose layer is gone, or whose stored object is no longer the one in
    the stack. Raised rather than skipped, because an item that silently
    declines to apply leaves undo and redo describing different documents.
    """


class HistoryItem(ABC):
    """One reversible edit."""

    #: Shown in the Edit menu as "Undo <description>". Set by the caller that
    #: records the item, because only it knows what the user thinks they did:
    #: "Pencil" rather than "set layer pixels".
    description: str = "Edit"

    #: Set by whoever pushed the item, to say what produced it; history never
    #: reads it. Opaque here, so `core/` knows nothing of operations or macros.
    #: A plain instance attribute rather than a dataclass field, so equality
    #: and `dataclasses.replace` ignore it: a gesture's merged item is untagged.
    provenance: object | None = None

    @abstractmethod
    def apply(self, document: Document, *, forward: bool) -> None:
        """Apply this item to `document`; `forward` is redo, else undo."""

    @property
    def nbytes(self) -> int:
        """What this item costs the stack's budget. Zero for the tiers that
        store references rather than pixels."""
        return 0

    @property
    def damage(
        self,
    ) -> tuple[int, Rect] | StructuralDamage | FieldDamage | FieldsDamage | None:
        """What applying this item changed on screen, as `(layer uid, rect)`,
        or None for "unknown: recomposite everything". A structural item may
        answer a `StructuralDamage` instead, describing the list change.

        A `FieldDamage` is the one claim an item may make without having
        written pixels: it asserts that no pixel changed at all, only a
        display field of one layer, so the change shows only where that
        layer has coverage. That is exact for every blend mode, because a
        pixel the layer does not cover leaves the "over" unchanged. A group
        whose every child makes one, each on a different layer, answers the
        set of them as a `FieldsDamage`.

        A claim is the item asserting it changed only that layer's pixels,
        and only inside that rect. The compositor's fingerprint still catches
        any other change (a reorder, a palette edit, a second layer), but a
        pixel written *outside* the rect on the named layer would stay stale
        on screen with nothing to detect it. So only an item that wrote the
        pixels itself may claim one, and the default claims nothing.
        """
        return None
