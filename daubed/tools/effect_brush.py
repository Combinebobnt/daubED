"""Effect Brush: a stroke that paints an operation's output instead of a colour.

The Brush's shape with a different source. `BrushTool` already owns the
per-stroke coverage buffer, accumulation by maximum, the per-tile flush from
the stroke's `before`, the selection clip and the Smooth/Stipple branch; what
differs is the one thing every stroke tool decides for itself, which is what a
covered pixel is written as. Here that is the chosen Adjustments or Effects
operation's result at that pixel, so the dab's coverage reveals the effect the
way a soft Brush reveals a colour.

**Always the coverage path.** The hard disc write would ask the effect once
per dab over overlapping squares; the flush asks once per tile per segment.
The cost is one `h x w` uint8 buffer per stroke, which a soft Brush pays too.

**The effect is a function of the layer as it was at the press, never the
live one.** A blur that read the stroke's own output would depend on the
drag's direction and speed, which is the Clone Stamp's reason for sampling the
scratch. A per-pixel transform is applied to `before`, the scratch's pixels.
A window effect (anything reading neighbours or position) is built against a
stand-in document whose active layer is frozen: the scratch's own clone on a
small layer, one extra copy of the layer on a large one, where the scratch is
per tile and holds only what the stroke touched.

**Window effects are rendered a tile at a time and kept for the stroke**, on
the scratch's own tile grid, least recently used first out at
`TILE_CACHE_CAP`. An evicted tile renders to the same bytes again, because its
source is frozen.

**The selection is applied exactly once.** A window effect's `render` already
masks and feathers by the selection, and a transform's does not. A hard
selection is 0 or 1, so clipping the dab by it as well squares nothing. Under
a feathered one, only a window effect is the problem: the dab is clipped by
the selection's support instead (every pixel with any coverage), built once at
the press, so the feather is the render's alone. A transform keeps the
Brush's own feathered clip, which is then the only place it is applied.

**The values are the operation's current ones** (the fixed entries below
aside), read through `ToolContext.operation_values`, so the brush paints what
the menu item would apply. A context without that callback (a headless
test) gets a fresh instance at its schema defaults.

**Whether the effect can run is asked at the press**, before any scratch
opens: the operation's own `can_run`, then whether it has anything to show at
these values. The strip's combo cannot grey single entries, and the paint
path must not rest on a control having been greyed. One refusal is asked
about twice: on an indexed image with a selection, an effect is asked again
without the selection (`without_selection`), and a colour effect that then
agrees paints, since what its menu item refuses there is a palette edit the
brush never makes.

**On an indexed image a colour effect moves pixels between palette entries
and leaves the palette alone.** The operation's own menu item edits the
palette there, which a brush cannot do under one stroke. So the transform is
run over the palette's colours once, at the press, and each index is mapped
to the entry nearest its result among those of its own alpha, an index
winning a tie with itself (`colour_shift.remap_lut`, the Recolour tool's
rule). Nothing is stored as RGBA and nothing is requantised. An effect that
changes transparency is refused there: no entry of another alpha is a
pixel's own colour.

**Dodge, Burn and Sponge are fixed entries** (`FIXED_EFFECTS`): an operation
at values this module holds, on a private instance, so they neither read nor
move what that operation's menu item is set to. Strength is their one amount.

**Strength scales coverage after accumulation**, the Eraser's rule: one stroke
caps at Strength, and a second, recomputing from the layer as it now stands,
goes further.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from daubed.core.colour_shift import remap_lut
from daubed.core.geometry import Rect
from daubed.core.history.scratch import TILE_SIZE, CloneScratch
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.tools.base import BoolOption, ChoiceOption, IntOption, ToolContext
from daubed.tools.brush import MAX_SMOOTHING, MIN_SIZE, BrushTool
from daubed.tools.paint_options import antialias_option, edge_option, hardness_option
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING, tip_option

#: Operations left off the Effect list though they preview: the first tile of
#: each is a render of the whole layer (half a second or more at 2048x2048), and a
#: preview render reports no progress, so the press would freeze with no bar.
NOT_BRUSHABLE = (
    "extremes_gradient", "relight", "remove_background", "simplify_regions", "smart_fill",
)

#: Rendered window-effect tiles kept per stroke: 16 MB of truecolour.
TILE_CACHE_CAP = 256

DEFAULT_EFFECT = "blur"


class FixedEffect(NamedTuple):
    """An Effect entry that is an operation at values held here."""

    key: str
    label: str
    operation: str
    values: Mapping[str, object]


def _fixed(name: str, label: str, operation: str, **values) -> FixedEffect:
    # Read-only: a caller writing the map would retune the entry for good.
    return FixedEffect(FIXED_PREFIX + name, label, operation, MappingProxyType(values))


#: What every fixed entry's key starts with. An operation is listed under
#: its own name, so the prefix keeps "dodge" free for an addon to register,
#: and the operation registry refuses a late name that starts with it.
FIXED_PREFIX = "fixed:"

#: Listed first, in this order. Each is the whole of its effect at Strength
#: 100: one stop lighter, one stop darker, no colour left.
FIXED_EFFECTS = (
    _fixed("dodge", "Dodge", "exposure", exposure=1.0),
    _fixed("burn", "Burn", "exposure", exposure=-1.0),
    _fixed("sponge", "Sponge", "vibrance", amount=-100),
)

#: What a press says when the chosen operation is not one the brush offers,
#: such as an addon effect that has since been unloaded.
EFFECT_GONE = "This effect is no longer available. Choose another."

#: An effect that changes transparency: no entry of another alpha stands in.
INDEXED_ALPHA_EFFECT = "On an indexed image the Effect Brush cannot paint {label}."

#: A colour effect whose result is nearest, for every entry, to the entry itself.
INDEXED_NO_ENTRY = "{label} moves no colour onto another palette entry here."

EFFECT_TIP = (
    "What the brush paints. Dodge lightens, Burn darkens and Sponge takes "
    "colour out, each by a fixed amount that Strength scales. Any other "
    "entry is that adjustment or effect at its current settings, which "
    "Settings changes without applying anything."
)

#: Why Settings is greyed for a fixed entry.
FIXED_NO_SETTINGS = "{label} is fixed: Strength sets how much of it a stroke applies."

#: The command the options strip shows as this tool's Settings button.
SETTINGS_COMMAND = "effects-brush-settings"

STRENGTH_TIP = (
    "How much of the effect one stroke can apply. A second stroke applies more."
)

_PREVIEW_HOOKS = ("preview_transform", "preview_alpha_transform", "preview_window")

_CHOICES: tuple[tuple[str, str], ...] = ()
#: The operation registry generation `_CHOICES` was built from, or None.
_CHOICES_AT: int | None = None


def brushable(operation_cls) -> bool:
    """Whether the brush offers `operation_cls`: it writes the active layer
    and overrides at least one of the three preview hooks, which are the only
    way to ask an operation for its pixels over a rect."""
    from daubed.ops.base import Operation

    if getattr(operation_cls, "name", "") in NOT_BRUSHABLE:
        return False
    if not getattr(operation_cls, "per_layer", True):
        return False
    return any(
        getattr(operation_cls, hook, None) is not getattr(Operation, hook)
        for hook in _PREVIEW_HOOKS
    )


def without_selection(document):
    """A read-only stand-in for an indexed `document` minus its selection, or
    None where there is no selection to drop or the image is not indexed.

    A colour effect's menu item refuses a selection on an indexed image,
    because it would recolour the whole palette. The brush edits no palette
    and clips by the selection itself, so it, and its Settings dialog, ask
    the operation about this stand-in instead.
    """
    if document.kind is not PixelKind.INDEX8 or document.selection is None:
        return None
    from daubed.ops.recolour_chain import view

    bare = view(document, document.active_layer, document.palette)
    bare.selection = None
    return bare


def effect_label(operation_cls, name: str) -> str:
    """The operation's title as the Effect list shows it, without the menu
    row's trailing dots. One a fixed entry already goes by gains the
    operation's name, so the two rows and their undo steps read apart."""
    title = str(getattr(operation_cls, "title", "") or "")
    label = title.strip().rstrip(".").strip() or name
    if any(label.casefold() == fixed.label.casefold() for fixed in FIXED_EFFECTS):
        return f"{label} ({name})"
    return label


def fixed_effect(key: str) -> FixedEffect | None:
    """The fixed entry `key` names, or None for an operation's own name."""
    for fixed in FIXED_EFFECTS:
        if fixed.key == key:
            return fixed
    return None


def effect_choices() -> tuple[tuple[str, str], ...]:
    """`(key, label)`: the fixed entries, then every brushable operation
    under its own name, by label.

    Computed from the registry and cached on its generation, so an addon or
    JSON operation joins the list without one being kept by hand. `daubed.ops`
    is imported on use: it imports every operation module, and nothing in this
    package needs it until a schema is asked for.
    """
    global _CHOICES, _CHOICES_AT
    from daubed.ops import OPERATION_REGISTRY

    if _CHOICES_AT != OPERATION_REGISTRY.generation:
        entries = OPERATION_REGISTRY.entries()
        fixed = [
            (entry.key, entry.label)
            for entry in FIXED_EFFECTS
            if entry.operation in entries and brushable(entries[entry.operation])
        ]
        pairs = [
            (name, effect_label(cls, name))
            for name, cls in entries.items()
            if brushable(cls)
        ]
        pairs.sort(key=lambda pair: (pair[1].casefold(), pair[0]))
        _CHOICES = (*fixed, *pairs)
        _CHOICES_AT = OPERATION_REGISTRY.generation
    return _CHOICES


class EffectBrushTool(BrushTool):
    """The Brush's shape, revealing an operation's result under the stroke."""

    name = "effect_brush"
    title = "Effect Brush"
    history_description = "Effect Brush"

    #: There is no second effect for the other button to paint.
    wants_secondary_drag = False

    strip_commands = (SETTINGS_COMMAND,)

    def __init__(self) -> None:
        super().__init__()
        #: The operation, its values and its label, latched at the press.
        self._operation = None
        self._values: dict | None = None
        self._label = ""
        #: A per-pixel effect's two transforms, either one None; both None
        #: for a window effect.
        self._transform = None
        self._alpha_transform = None
        #: On an indexed image, the colour transform as an index-to-index table.
        self._lut: np.ndarray | None = None
        #: A window effect's `render(rect)` over the frozen layer, its tiles
        #: by `(row, col)`, and the hard clip standing in for a feathered
        #: selection. All None or empty for a per-pixel effect.
        self._render = None
        self._tiles: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._clip: Selection | None = None
        #: Whether this stroke has an effect to paint. False outside a stroke.
        self._ready = False

    def options_schema(self) -> tuple[IntOption | BoolOption | ChoiceOption, ...]:
        return (
            ChoiceOption(
                name="effect",
                label="Effect",
                choices=effect_choices(),
                default=DEFAULT_EFFECT,
                tip=EFFECT_TIP,
            ),
            IntOption(
                name="size",
                label="Size",
                minimum=MIN_SIZE,
                maximum=MAX_SIZE,
                default=15,
                suffix=" px",
                tip="Brush width, in pixels.",
            ),
            tip_option(),
            hardness_option(75),
            IntOption(
                name="strength",
                label="Strength",
                minimum=1,
                maximum=100,
                default=100,
                suffix=" %",
                tip=STRENGTH_TIP,
            ),
            antialias_option(),
            edge_option(),
            IntOption(
                name="spacing",
                label="Spacing",
                minimum=1,
                maximum=MAX_SPACING,
                default=1,
                suffix=" px",
                tip="Distance between dabs along the stroke. 1 is continuous.",
            ),
            IntOption(
                name="smoothing",
                label="Smoothing",
                minimum=0,
                maximum=MAX_SMOOTHING,
                default=4,
                suffix=" px",
                tip="Stroke smoothing: averages the stroke's path over this "
                "many screen pixels either side. Needs Anti-alias. 0 is off.",
            ),
        )

    # ------------------------------------------------------------------
    # The effect
    # ------------------------------------------------------------------

    def _resolve(self, ctx: ToolContext) -> bool:
        """Latch the chosen operation and what kind of effect it is, saying
        why not through `show_status` when the press must be refused."""
        from daubed.ops import OPERATIONS
        from daubed.ops.palette_space import unchanged

        name = self.option("effect")
        fixed = fixed_effect(name)
        if fixed is not None:
            name = fixed.operation
        cls = OPERATIONS.get(name)
        if cls is None or not brushable(cls):
            ctx.show_status(EFFECT_GONE)
            return False
        held = None if fixed is not None else ctx.operation_values(name)
        if held is None:
            operation = cls()
            if fixed is not None:
                # A private instance: the menu item's own values stay as they are.
                for option, value in fixed.values.items():
                    operation.set_option(option, value)
            values = operation.options
        else:
            operation, values = held
        values = dict(values)
        label = fixed.label if fixed is not None else effect_label(cls, name)
        document = ctx.document
        indexed = document.kind is PixelKind.INDEX8

        availability = operation.can_run(document, values)
        if not availability.enabled and (bare := without_selection(document)) is not None:
            again = operation.can_run(bare, values)
            if not again.enabled:
                # Deselecting would not help either: say the reason that stands.
                availability = again
            elif operation.preview_transform(values, bare) is not None:
                # Only a colour effect: a window effect's refusal is its own.
                document, availability = bare, again
        if not availability.enabled:
            ctx.show_status(availability.reason)
            return False

        # The order `core.preview` asks in: the two transforms, then the window.
        transform = operation.preview_transform(values, document)
        alpha_transform = operation.preview_alpha_transform(values, document)
        per_pixel = transform is not None or alpha_transform is not None
        if transform is unchanged:
            transform = None
        lut = None
        if per_pixel:
            if transform is None and alpha_transform is None:
                ctx.show_status(f"{label} changes nothing at its current settings.")
                return False
            if indexed:
                if alpha_transform is not None:
                    ctx.show_status(INDEXED_ALPHA_EFFECT.format(label=label))
                    return False
                palette = document.palette
                # A copy: the transform is handed colours it may write.
                lut = remap_lut(palette, transform(np.array(palette.entries[:, :3])))
                if np.array_equal(lut, np.arange(256, dtype=np.uint8)):
                    ctx.show_status(INDEXED_NO_ENTRY.format(label=label))
                    return False
        elif operation.preview_window(values, document) is None:
            # Asked of the live document only to learn whether there is
            # anything to paint; the stroke's own render is built frozen.
            ctx.show_status(f"{label} changes nothing at its current settings.")
            return False

        self._operation = operation
        self._values = values
        self._label = label
        self._transform = transform
        self._alpha_transform = alpha_transform
        self._lut = lut
        return True

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        # Every refusal of this tool's own comes before the base opens a
        # scratch: a press that will paint nothing must not clone a layer.
        if not ctx.check_paint() or not self._resolve(ctx):
            self._drop_effect()
            return
        self.history_description = f"{type(self).history_description} ({self._label})"
        super().on_press(ctx, x, y, modifiers)
        if self._layer is None:
            # The base refused (the copy limit) without reaching `_reset`.
            self._drop_effect()

    def _begin_stroke(self, ctx: ToolContext) -> None:
        super()._begin_stroke(ctx)
        self._tiles = OrderedDict()
        self._clip = None
        self._render = None
        if self._operation is None:
            return
        if self._transform is not None or self._alpha_transform is not None:
            self._ready = True
            return

        from daubed.ops.recolour_chain import view

        document = ctx.document
        scratch = self._scratch
        frozen = (
            scratch.before
            if isinstance(scratch, CloneScratch)
            else self._layer.clone_content()
        )
        stand_in = view(document, frozen, document.palette)
        self._render = self._operation.preview_window(self._values, stand_in)
        if self._render is None:
            # The press asked the live document and was told otherwise.
            ctx.show_status(f"{self._label} changes nothing at its current settings.")
            return
        selection = document.selection
        if selection is not None and selection.coverage is not None:
            # The render feathers; clipping the dab by the feather too would square it.
            support = selection.coverage_window(document.rect) > 0
            self._clip = Selection.from_mask(document.rect, support)
        self._ready = True

    def _drop_effect(self) -> None:
        self._operation = None
        self._values = None
        self._label = ""
        self._transform = None
        self._alpha_transform = None
        self._lut = None
        self._render = None
        self._tiles = OrderedDict()
        self._clip = None
        self._ready = False
        # Back to the class's own name for the next stroke.
        self.__dict__.pop("history_description", None)

    def _reset(self) -> None:
        super()._reset()
        self._drop_effect()

    def _changed_pixels(self) -> bool:
        # An effect at values that move nothing (Curves at a straight line)
        # paints every pixel as it was. A per-tile scratch drops that itself.
        scratch = self._scratch
        if isinstance(scratch, CloneScratch):
            return not np.array_equal(self._layer.pixels, scratch.before.pixels)
        return True

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _blend_mode(self, layer) -> BlendMode:
        # Declares no `blend` option: the effect is the blend.
        return BlendMode.NORMAL

    def _needs_coverage(self, layer, value) -> bool:
        return True

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        # Without an effect a dab would only accumulate coverage for a flush
        # that has nothing to write.
        if not self._ready:
            return None
        if self._clip is not None:
            selection = self._clip
        return super()._stamp(layer, x, y, size, value, selection, side=side)

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        # The between-pixels dab, `_stamp`'s twin: it substitutes the clip too.
        if not self._ready:
            return None
        if self._clip is not None:
            selection = self._clip
        return super()._stamp_fine(layer, kernel, left, top, size, value, selection)

    def _tile(self, row: int, col: int, layer) -> np.ndarray:
        """The window effect over tile `(row, col)`, clipped to the layer as
        the scratch clips its own tiles: a render's rect must lie inside the
        document."""
        key = (row, col)
        tile = self._tiles.get(key)
        if tile is not None:
            self._tiles.move_to_end(key)
            return tile
        height, width = layer.pixels.shape[:2]
        x0, y0 = col * TILE_SIZE, row * TILE_SIZE
        rect = Rect(x0, y0, min(TILE_SIZE, width - x0), min(TILE_SIZE, height - y0))
        tile = self._render(rect)
        self._tiles[key] = tile
        while len(self._tiles) > TILE_CACHE_CAP:
            self._tiles.popitem(last=False)
        return tile

    def _effect_over(self, before, origin_x: int, origin_y: int) -> np.ndarray:
        """The effect's pixels over the rect `before` covers.

        `_end_segment` flushes one tile at a time, so the rect lies inside
        one tile of the grid the cache is keyed on.
        """
        if self._lut is not None:
            return self._lut[before]
        if self._render is None:
            # `before` is a read-only view of the scratch.
            effect = np.array(before, copy=True)
            if self._transform is not None:
                effect[..., :3] = self._transform(effect[..., :3])
            if self._alpha_transform is not None:
                effect[..., 3] = self._alpha_transform(effect[..., 3])
            return effect
        height, width = before.shape[:2]
        row, col = origin_y // TILE_SIZE, origin_x // TILE_SIZE
        tile = self._tile(row, col, self._layer)
        y0, x0 = origin_y - row * TILE_SIZE, origin_x - col * TILE_SIZE
        return tile[y0 : y0 + height, x0 : x0 + width]

    def _write(self, region, before, coverage, value, origin_x, origin_y, stipple):
        # Scaled after accumulation, as the Eraser's Strength is.
        coverage = coverage * (int(self.option("strength")) / 100.0)
        effect = self._effect_over(before, origin_x, origin_y)
        if stipple or before.ndim == 2:
            painted = self._stipple_mask(coverage, origin_x, origin_y)
            region[:] = before
            region[painted] = effect[painted]
        else:
            # `blend_through` takes uint8 coverage and refuses anything else.
            region[:] = blend_through(
                before, effect, np.rint(coverage * 255.0).astype(np.uint8)
            )


__all__ = [
    "DEFAULT_EFFECT",
    "EFFECT_GONE",
    "FIXED_EFFECTS",
    "FIXED_NO_SETTINGS",
    "FIXED_PREFIX",
    "INDEXED_ALPHA_EFFECT",
    "INDEXED_NO_ENTRY",
    "NOT_BRUSHABLE",
    "SETTINGS_COMMAND",
    "TILE_CACHE_CAP",
    "EffectBrushTool",
    "FixedEffect",
    "brushable",
    "effect_choices",
    "effect_label",
    "fixed_effect",
    "without_selection",
]
