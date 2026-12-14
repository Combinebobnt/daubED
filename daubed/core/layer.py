"""A single layer's pixel buffer (indexed uint8 or straight RGBA8) plus display
metadata.

`PixelKind` and `BlendMode` live here rather than in document.py on purpose:
`Layer.kind` returns a `PixelKind`, so defining it one module up would make
layer -> document -> layer circular. document.py and flatten.py import them
from here.

**There is deliberately no display cache on Layer.** An earlier draft of the
model gave it a premultiplied QImage slot; that is replaced by `uid` (process
-unique, stable across reorder) and `revision` (bumped by edits to the layer's
own content), with `render/` keying its cache off the `(uid, revision)` pair and owning the
Qt buffer lifetime. Two reasons it has to be this way round: the eventual
snapshot-undo tier deep-copies layers, and deep-copying a QImage silently
invalidates the numpy view over it; and keeping Qt objects out of core makes
the headless guarantee true *by type* rather than merely by import, which the
import guard test cannot check. `id()` is unusable as identity (recycled after
GC) and value-equality is unusable (two identical layers are still two
layers), hence an explicit counter.

Every scalar mutator is a pure (target, field, old, new) triple. That is the
exact shape a parametric-undo tier would store and replay, so building one
is a lookup plus a `set_field` call rather than new history code.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from daubed.core.geometry import Size

if TYPE_CHECKING:  # pragma: no cover - typing only
    from daubed.core.document import Document

_uid_counter = itertools.count(1)


def next_uid() -> int:
    """Mint a process-local uid shared by layers and layer groups."""
    return next(_uid_counter)


class PixelKind(Enum):
    """Uniform per document: a document is entirely indexed or entirely RGBA."""

    INDEX8 = "index8"  # (h,w) uint8 palette indices
    RGBA8 = "rgba8"  # (h,w,4) uint8 STRAIGHT (not premultiplied) RGBA


class BlendMode(Enum):
    """The W3C separable blend modes: all twelve implemented, in core.blend.

    Separable means each channel blends independently of the other two. The
    four non-separable W3C modes (Hue, Saturation, Color, Luminosity) are
    absent rather than pending: they need whole-triple luminosity and
    saturation helpers that nothing else in the program wants.

    Indexed documents never blend at all (topmost non-transparent index
    wins), so this applies to RGBA documents only.
    """

    NORMAL = "normal"
    MULTIPLY = "multiply"
    SCREEN = "screen"
    OVERLAY = "overlay"
    DARKEN = "darken"
    LIGHTEN = "lighten"
    COLOR_DODGE = "color-dodge"
    COLOR_BURN = "color-burn"
    HARD_LIGHT = "hard-light"
    SOFT_LIGHT = "soft-light"
    DIFFERENCE = "difference"
    EXCLUSION = "exclusion"


#: Every place that offers a blend mode lists them in this order, grouped the
#: way most editors do: a "darken" cluster, a "lighten" cluster, a "contrast"
#: cluster, and Difference / Exclusion left on their own since neither is a
#: darken/lighten/contrast variant. Normal leads, ungrouped. Here rather than
#: in the layers panel so the paint tools' Blend option reads the same list.
BLEND_MODE_GROUPS = (
    (BlendMode.NORMAL,),
    (BlendMode.DARKEN, BlendMode.MULTIPLY, BlendMode.COLOR_BURN),
    (BlendMode.LIGHTEN, BlendMode.SCREEN, BlendMode.COLOR_DODGE),
    (BlendMode.OVERLAY, BlendMode.HARD_LIGHT, BlendMode.SOFT_LIGHT),
    (BlendMode.DIFFERENCE, BlendMode.EXCLUSION),
)

#: The blend modes offered: all of them, because the compositor now implements
#: every mode the model can name.
#:
#: The rule this expresses has not changed: the vocabulary a control offers
#: must be what the program actually does, not what the enum happens to list.
#: It is spelled as the whole enum (via `BLEND_MODE_GROUPS`) because those two
#: sets are now genuinely the same set, and a test drives each mode through a
#: real flatten rather than comparing this tuple against `BlendMode`, which
#: would only check the panel against itself.
SUPPORTED_BLEND_MODES = tuple(
    mode for group in BLEND_MODE_GROUPS for mode in group
)


def blend_mode_label(mode: BlendMode) -> str:
    """"color-dodge" -> "Color Dodge".

    Derived rather than tabulated: `.title()` alone leaves the hyphen in place
    and gives "Color-Dodge", and a hand-written label table is one more thing
    to forget when a mode is added.
    """
    return mode.value.replace("-", " ").title()


#: `SUPPORTED_BLEND_MODES` as `((value, label), ...)`, the shape a tool's
#: `ChoiceOption` takes. The stored value is `BlendMode.value`.
BLEND_CHOICES = tuple(
    (mode.value, blend_mode_label(mode)) for mode in SUPPORTED_BLEND_MODES
)


#: Scalar fields a parametric undo item can set generically via set_field().
SCALAR_FIELDS = ("name", "visible", "locked", "opacity", "blend_mode", "frame")


@dataclass(frozen=True)
class FrameInfo:
    """A layer's animation-frame metadata: how long it is shown for, when the
    document it belongs to is an animation.

    `delay_ms` only, no disposal field: disposal is re-derived on every save
    from the fact that every frame is now a full-canvas composed picture, so
    a stored disposal value would describe a decision nothing reads back.
    Frozen because a `FrameInfo` is replaced wholesale, never mutated
    in place, the same discipline `Palette` uses for the same reason: an
    aliased mutable value edited later would silently rewrite a history
    record.
    """

    delay_ms: int


@dataclass(eq=False)
class Layer:
    """One layer of a document. Mutable, through mutators that bump `revision`.

    eq=False keeps identity-based equality: two layers with identical contents
    are still two distinct layers, and `uid` is what tells them apart.
    """

    pixels: np.ndarray  # (h,w) uint8 indices, or (h,w,4) uint8 straight RGBA
    name: str = "Layer"
    visible: bool = True
    locked: bool = False
    opacity: float = 1.0
    blend_mode: BlendMode = BlendMode.NORMAL

    uid: int = field(default_factory=next_uid)
    revision: int = 0

    # None until a loader or an edit gives this layer a delay. A scalar field, so
    # a delay edit is a recorded set_field that replaces the frozen value whole.
    frame: FrameInfo | None = None
    group_uid: int | None = None

    def __post_init__(self) -> None:
        self._validate_pixels(self.pixels)
        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"opacity must be in 0.0..1.0, got {self.opacity}")
        if not isinstance(self.blend_mode, BlendMode):
            raise TypeError(f"blend_mode must be a BlendMode, got {self.blend_mode!r}")

    @staticmethod
    def _validate_pixels(pixels: np.ndarray) -> None:
        if not isinstance(pixels, np.ndarray):
            raise TypeError(
                f"pixels must be a numpy array, got {type(pixels).__name__}"
            )
        if pixels.dtype != np.uint8:
            raise TypeError(f"pixels must be uint8, got {pixels.dtype}")
        if pixels.ndim == 2:
            return
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            return
        raise ValueError(
            f"pixels must be (h,w) indexed or (h,w,4) RGBA, got shape {pixels.shape}"
        )

    # ------------------------------------------------------------------
    # Derived state
    # ------------------------------------------------------------------

    @property
    def kind(self) -> PixelKind:
        """Derived from array rank, never stored, so it cannot disagree with
        the buffer it describes."""
        return PixelKind.INDEX8 if self.pixels.ndim == 2 else PixelKind.RGBA8

    @property
    def size(self) -> Size:
        return Size(int(self.pixels.shape[1]), int(self.pixels.shape[0]))

    @property
    def is_plain_normal(self) -> bool:
        """True when this layer contributes with no arithmetic at all: fully
        opaque, Normal blend, visible. The flatten short-circuit keys off it."""
        return (
            self.visible
            and self.opacity == 1.0
            and self.blend_mode is BlendMode.NORMAL
        )

    def is_invisible(self, palette=None) -> bool:
        """True when this layer adds nothing to the composite at all: hidden,
        or covering no pixel. Adding, removing or moving such a layer leaves
        the display unchanged, which lets the compositor skip the recomposite.

        Truecolour: opacity 0, or alpha 0 everywhere. Indexed: every pixel is
        an index `palette` composites as transparent. Opacity does not count
        there, since indexed stacks ignore it. `palette` is required for an
        indexed layer. Measured at 5000x5000: about 4 ms for truecolour, 1 ms
        for a uniform indexed layer, 26 ms for a mixed one (a LUT gather).
        """
        if not self.visible:
            return True
        if self.kind is PixelKind.INDEX8:
            if palette is None:
                raise ValueError("an indexed layer needs its palette to answer")
            lut = palette.opaque_lut
            low, high = int(self.pixels.min()), int(self.pixels.max())
            if low == high:
                return not lut[low]
            return not lut[self.pixels].any()
        if self.opacity == 0.0:
            return True
        return int(self.pixels[:, :, 3].max()) == 0

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def set_field(self, name: str, value) -> bool:
        """Set one scalar field, bumping `revision` only if it actually changed.

        The generic entry point the parametric-undo tier replays against.
        Returns whether anything changed, so a caller can skip recording a
        no-op edit.
        """
        if name not in SCALAR_FIELDS:
            raise KeyError(f"{name!r} is not a settable scalar field of Layer")
        if name == "opacity":
            value = float(value)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"opacity must be in 0.0..1.0, got {value}")
        elif name == "blend_mode" and not isinstance(value, BlendMode):
            raise TypeError(f"blend_mode must be a BlendMode, got {value!r}")
        elif name == "name":
            value = str(value)
        elif name in ("visible", "locked"):
            value = bool(value)
        elif name == "frame" and not (value is None or isinstance(value, FrameInfo)):
            raise TypeError(f"frame must be a FrameInfo or None, got {value!r}")

        if getattr(self, name) == value:
            return False
        setattr(self, name, value)
        self.revision += 1
        return True

    def set_name(self, name: str) -> bool:
        return self.set_field("name", name)

    def set_visible(self, visible: bool) -> bool:
        return self.set_field("visible", visible)

    def set_locked(self, locked: bool) -> bool:
        return self.set_field("locked", locked)

    def set_opacity(self, opacity: float) -> bool:
        return self.set_field("opacity", opacity)

    def set_blend_mode(self, blend_mode: BlendMode) -> bool:
        return self.set_field("blend_mode", blend_mode)

    def set_group(self, uid: int | None) -> None:
        """Set the parent without invalidating the layer's own thumbnail.

        Regrouping changes the stack, not the layer's pixels; the structural
        edit must touch the document instead.
        """
        self.group_uid = uid

    def touch(self, rect=None) -> None:
        """Mark the pixel buffer as changed after an in-place edit.

        `rect` is accepted and ignored: partial invalidation arrives with the
        real compositor, and taking the argument now means that lands without
        a signature change at every call site.
        """
        self.revision += 1

    # ------------------------------------------------------------------
    # Copying: two distinct operations, both needed
    # ------------------------------------------------------------------

    def replacement(self, pixels: np.ndarray, *, keep_uid: bool) -> Layer:
        """A new object with supplied pixels, all metadata, and revision zero.

        Palette remaps keep the uid so earlier pixel history still finds this
        layer. Geometry and kind conversions start a new identity because the
        old pixel history is about a different layout. In either case the old
        object must survive unchanged so structural undo can put it back.
        """
        return Layer(
            pixels=pixels,
            name=self.name,
            visible=self.visible,
            locked=self.locked,
            opacity=self.opacity,
            blend_mode=self.blend_mode,
            uid=self.uid if keep_uid else next_uid(),
            frame=self.frame,
            group_uid=self.group_uid,
        )

    def clone_content(self) -> Layer:
        """A deep copy for snapshots: same uid, same revision."""
        clone = self.replacement(self.pixels.copy(), keep_uid=True)
        clone.revision = self.revision
        return clone

    def duplicate(self, name: str | None = None) -> Layer:
        """A deep copy that is a *new layer*: fresh uid, revision reset.

        For the Layers panel's Duplicate command.
        """
        duplicate = self.replacement(self.pixels.copy(), keep_uid=False)
        duplicate.name = name if name is not None else f"{self.name} copy"
        return duplicate

    def __repr__(self) -> str:
        return (
            f"Layer(uid={self.uid}, name={self.name!r}, kind={self.kind.value}, "
            f"size={self.size.w}x{self.size.h}, visible={self.visible}, "
            f"opacity={self.opacity}, revision={self.revision})"
        )


def layer_refusal(
    layer: Layer, document: Document | None = None, *, check_active_group: bool = True
) -> str:
    """Why `layer` refuses pixels, as a sentence for the status bar, or ""
    when it accepts them.

    The one wording for the tools, the operations and the window's own Cut,
    Delete and Paste, so a refusal reads the same whichever control ran into
    it. Here rather than in `tools/` so an operation can ask it without
    `ops/` importing `tools/`; `tools/base.py` re-exports the same object.

    Use `check_active_group=False` for an explicit or already latched target:
    selection no longer matters, but its inherited lock and visibility do.
    """
    group = None
    if document is not None and document.layer_groups:
        from daubed.core.layer_tree import active_group, first_blocking_group

        if check_active_group and (selected := active_group(document)) is not None:
            if layer is document.active_layer:
                return f'"{selected.name}" is a layer group. Select a layer to paint on it.'
        group = first_blocking_group(document, layer)
    if layer.locked:
        return f"{layer.name} is locked."
    if not layer.visible:
        return f"{layer.name} is hidden."
    if group is not None:
        state = "locked" if group.locked else "hidden"
        return f'Layer group "{group.name}" is {state}.'
    return ""
