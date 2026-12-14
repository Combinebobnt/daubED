"""What an operation *would* do, rendered without doing it.

A dialog with a live preview has two ways to work and only one of them is
safe. Writing the transformed pixels into the layer and restoring them on
cancel is the obvious one, and it is rejected here outright: a crash between
the write and the restore leaves the user's document silently wrong with no
history item able to reverse it, every other reader of `layer.pixels` (the
thumbnail, the cursor readout, the clipboard) sees preview pixels as truth,
and the write has no honest answer for the compositor, since `touch()`
without `accounts_for=` forces a full recomposite per drag event while
`accounts_for=` would be a lie about a write that is going to be reverted.

Applying and undoing through the real history stack is rejected for a
different reason: `record_snapshot` stores whole-layer clones, so a
5000x5000 RGBA layer is 200 MB per item and two or three preview steps evict
the user's genuine undo history.

**So a preview is a spec, not an edit.** It says which layer a transform
would rewrite and through what, the canvas renders it at paint time over the
exposed area alone, and nothing here touches the document, calls `touch()`,
reaches the history tier or invalidates the compositor. The fingerprint does
not move, so the document strip keeps showing the real document, which is
correct. Cost is bounded by displayed pixels rather than document pixels.

**The spec carries a callable, not a table.** A three-table gather is what a
Levels-shaped adjustment wants, but a curve in HSV or CMYK is a per-pixel
colour function that is not three lookups, and both need this same seam. A
LUT is then just one transform (`ops/palette_space.py`'s `lut_transform`).

**Two spec kinds.** `TransformPreview` is a per-pixel function of colour
and/or alpha, which on an indexed document is a palette edit and so costs at
most 256 evaluations. `WindowPreview` is anything else: a callable that
returns the active layer's final pixels over a rect, which is what a spatial
effect (a blur reading its neighbours, a noise reading absolute position)
needs, since no per-pixel function of the old value can express it. A
`pointwise` one can render only the requested output samples below 1:1, even
if those samples gather their inputs elsewhere in the full-resolution layer.

**A run over several selected layers previews on every one of them**, as a
`LayersPreview` of one single-layer part per member, each built against a copy
of the document with that member active. Previewing the active layer alone
would show something other than what OK lands.

**The indexed composite flattens every layer.** A palette edit reaches every
layer at once, so a preview that gathered the active layer's indices alone
would drop whatever sits above it and show checkerboard wherever it is
transparent over something. Flattening runs through the *previewed* palette,
because an alpha transform changes which indices occlude and the committed
composite reads the new palette for that too.

**Frame View previews one layer, not the stack.** Given `frame`, a layer
uid, `previewed_window` and `previewed_indices` answer for that layer alone,
shown the way Frame View shows a frame: as its content, visible whatever its
own visibility, at full opacity and Normal blend, so the result is the
layer's pixels verbatim (previewed if it is the one being edited, through the
previewed palette on an indexed document). `frame=None` is the whole stack as
before, and every result without it is unchanged.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through

#: `(N, 3)` uint8 in, `(N, 3)` uint8 out, shape-agnostic so `(H, W, 3)` works
#: too. Declared here rather than imported from `ops/palette_space.py`, which
#: names the same shape: `core/` does not import `ops/`, and a test pins the
#: two definitions equal so they cannot drift apart unnoticed.
RgbTransform = Callable[[np.ndarray], np.ndarray]

#: `(N,)` uint8 in, `(N,)` uint8 out, alpha only. Declared twice for the same
#: reason as `RgbTransform`, and pinned equal to `ops/alpha_space.py`'s.
AlphaTransform = Callable[[np.ndarray], np.ndarray]

#: `render(rect)` for a `WindowPreview`: the active layer's final pixels over
#: `rect`, `(h, w, 4)` uint8 on truecolour or `(h, w)` indices on indexed.
#: A `pointwise` spec's render also takes `step=`.
WindowRender = Callable[[Rect], np.ndarray]


@dataclass(frozen=True, eq=False)
class TransformPreview:
    """One pending per-pixel transform, as data the canvas can render.

    `eq=False`, so consumers compare it by identity the way the floating
    block is compared: it holds a callable and a selection, which makes `==`
    ambiguous at best, and a fresh spec per value change is the normal case
    rather than something to deduplicate.

    Either transform may be None, never both: a spec that changes nothing is
    `preview_for` returning None instead, so the constructor refuses one.
    """

    #: Which layer this would rewrite. Ignored on an indexed document, where
    #: the edit is to the palette and so reaches every layer at once.
    layer_uid: int
    transform: RgbTransform | None = None
    selection: Selection | None = None
    alpha_transform: AlphaTransform | None = None

    def __post_init__(self) -> None:
        if self.transform is None and self.alpha_transform is None:
            raise ValueError("a TransformPreview needs a transform or an alpha_transform")


@dataclass(frozen=True, eq=False)
class WindowPreview:
    """One pending spatial edit, as a callable the canvas asks for pixels.

    `render(rect)` answers with the active layer's **final** pixels over
    `rect`: after the operation and after selection masking, and the original
    pixels wherever the operation does not write. Nothing here masks again,
    so a `render` that skipped the selection would show that honestly.
    `eq=False` for `TransformPreview`'s reason.
    """

    layer_uid: int
    render: WindowRender
    selection: Selection | None = None
    #: Whether `render(rect, step=s)` works and equals `render(rect)[::s, ::s]`
    #: byte for byte, without rendering the intervening output pixels.
    pointwise: bool = False
    #: The palette an indexed document's composite expands through, or None
    #: for the document's own. A chain of palette edits can split entries that
    #: were duplicates, which no transform of the old entries expresses.
    palette: Palette | None = None


@dataclass(frozen=True, eq=False)
class LayersPreview:
    """One operation previewed on several layers at once: one part per layer,
    each a single-layer spec built with that layer active.

    The parts are all one class, name distinct layers, and share one
    selection, since each was built from a copy of one document. `eq=False`
    for `TransformPreview`'s reason.
    """

    parts: tuple[TransformPreview | WindowPreview, ...]

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        object.__setattr__(self, "parts", parts)
        if len(parts) < 2:
            raise ValueError("a LayersPreview needs at least two parts")
        if len({part.layer_uid for part in parts}) != len(parts):
            raise ValueError("a LayersPreview's parts must name distinct layers")
        if len({type(part) for part in parts}) != 1:
            raise ValueError("a LayersPreview's parts must all be one kind")
        if any(part.selection is not parts[0].selection for part in parts):
            raise ValueError("a LayersPreview's parts must share one selection")

    @property
    def selection(self) -> Selection | None:
        return self.parts[0].selection

    @property
    def pointwise(self) -> bool:
        return all(getattr(part, "pointwise", False) for part in self.parts)

    @property
    def palette(self) -> Palette | None:
        """The palette the parts share, or None for the document's own. Read
        by `previewed_indices` from any spec that is not a palette edit."""
        palettes = [getattr(part, "palette", None) for part in self.parts]
        first = palettes[0]
        return first if all(palette is first for palette in palettes) else None


Preview = TransformPreview | WindowPreview | LayersPreview


def _part_for(preview: Preview, uid: int):
    """The single-layer spec `preview` holds for the layer `uid`, or None
    when it does not edit that layer."""
    if isinstance(preview, LayersPreview):
        for part in preview.parts:
            if part.layer_uid == uid:
                return part
        return None
    return preview if preview.layer_uid == uid else None


def runs_per_layer(operation, document, values: Mapping[str, Any] | None = None) -> bool:
    """Whether `operation` at `values` (its stored options when None) runs
    once per selected layer on `document`, rather than once.

    Here rather than beside the runner in `ops/` because the preview asks it
    too, and `core/` does not import `ops/`: it reads only the operation's
    `per_layer`, `written_layers` and preview hooks.

    True only when what it writes is exactly the active layer, so an addon
    writing several layers is not run over them N times. On an indexed image
    an operation with a per-pixel preview hook is a palette edit, which the
    preview shows once, so the run must happen once too."""
    if not type(operation).per_layer:
        return False
    chosen = operation.options if values is None else values
    written = operation.written_layers(document, chosen)
    if len(written) != 1 or written[0] is not document.active_layer:
        return False
    if document.palette is not None and (
        operation.preview_transform(chosen, document) is not None
        or operation.preview_alpha_transform(chosen, document) is not None
    ):
        return False
    return True


def preview_for(
    operation, values: dict[str, Any], document, layers=None
) -> Preview | None:
    """The spec for `operation` at `values`, or None if it previews nothing.

    The one place a dialog builds a spec, so the custom and generated dialogs
    cannot disagree about which layer or which selection a preview covers.
    The per-pixel hooks are asked first, then `preview_window`. `None` comes
    back for every operation that implements none of the three, which is the
    default.

    `layers`, indices of the selected layers, previews a run over all of
    them when there are two or more and the operation runs once per layer:
    a `LayersPreview` with one part per member, each built against its own
    copy of `document` with that member active, so per-layer state such as a
    histogram comes from the right layer. A palette edit on an indexed image
    stays the active layer's single spec, since it already reaches every
    layer. None if any member previews nothing.
    """
    if document is None:
        return None
    members = sorted(set(layers)) if layers is not None else []
    if len(members) > 1:
        if runs_per_layer(operation, document, values):
            return _layers_preview(operation, values, document, members)
    return _single_preview(operation, values, document)


def _layers_preview(operation, values, document, members) -> Preview | None:
    parts = []
    for index in members:
        probe = copy(document)
        probe.active_index = index
        part = _single_preview(operation, values, probe)
        if part is None:
            return None
        if document.palette is not None and isinstance(part, TransformPreview):
            # A transform on an indexed image is a palette edit, never per layer.
            return _single_preview(operation, values, document)
        parts.append(part)
    return LayersPreview(tuple(parts))


def _single_preview(operation, values: dict[str, Any], document) -> Preview | None:
    """`preview_for` for the active layer alone."""
    transform = operation.preview_transform(values, document)
    alpha_transform = operation.preview_alpha_transform(values, document)
    if transform is not None or alpha_transform is not None:
        return TransformPreview(
            layer_uid=document.layers[document.active_index].uid,
            transform=transform,
            selection=document.selection,
            alpha_transform=alpha_transform,
        )
    render = operation.preview_window(values, document)
    if render is None:
        return None
    pointwise = getattr(operation, "is_pointwise_window", None)
    return WindowPreview(
        layer_uid=document.layers[document.active_index].uid,
        render=render,
        selection=document.selection,
        pointwise=(pointwise(values, document) if pointwise is not None
                   else getattr(operation, "pointwise_window", False)),
    )


def alpha_transformed_palette(palette: Palette, transform: AlphaTransform) -> Palette:
    """`palette` with `transform` over its alpha column, RGB left alone.

    The one palette-alpha rewrite, shared by the preview and by the committed
    indexed path in `ops/alpha_space.py`, so the two cannot drift.
    `trns_length` is carried across verbatim, never derived: an edit that
    raises every entry to 255 would otherwise derive "no tRNS at all" and
    silently drop the chunk.
    """
    entries = np.array(palette.entries, dtype=np.uint8, copy=True)
    entries[:, 3] = transform(entries[:, 3])
    return Palette(entries=entries, trns_length=palette.trns_length)


def previewed_palette(
    palette: Palette,
    transform: RgbTransform | None,
    alpha_transform: AlphaTransform | None = None,
) -> Palette:
    """`palette` with `transform` over its RGB columns and `alpha_transform`
    over its alpha column, either one skipped when None.

    At most 256 evaluations however large the document is, which is what makes
    the indexed preview free enough to rebuild per drag. `trns_length` is
    carried across rather than derived, for the same reason
    `ops/palette_space.py`'s indexed path does it: that column *is* tRNS, and
    a colour transform that rewrote it would picture entries becoming
    transparent that the commit would leave alone.
    """
    if transform is not None:
        entries = np.array(palette.entries, dtype=np.uint8, copy=True)
        entries[:, :3] = transform(entries[:, :3])
        palette = Palette(entries=entries, trns_length=palette.trns_length)
    if alpha_transform is not None:
        palette = alpha_transformed_palette(palette, alpha_transform)
    return palette


def _active_window(
    preview: Preview, pixels: np.ndarray, mask, coverage, window: Rect, step: int
):
    """The active layer's previewed pixels over `window`, already stepped.

    `coverage` is the stepped uint8 coverage of a feathered selection, or None;
    with it the transform runs over the whole window and blends back, as the
    commit does, and `mask` is not read.
    """
    if isinstance(preview, WindowPreview):
        if step > 1 and preview.pointwise:
            return preview.render(window, step=step)
        rendered = preview.render(window)
        return rendered[::step, ::step] if step > 1 else rendered
    if coverage is not None:
        candidate = np.array(pixels, copy=True)
        if preview.transform is not None:
            candidate[:, :, :3] = preview.transform(candidate[:, :, :3])
        if preview.alpha_transform is not None:
            candidate[:, :, 3] = preview.alpha_transform(candidate[:, :, 3])
        return blend_through(pixels, candidate, coverage)
    pixels = np.array(pixels, copy=True)
    for transform, columns in (
        (preview.transform, slice(0, 3)),
        (preview.alpha_transform, 3),
    ):
        if transform is None:
            continue
        plane = pixels[:, :, columns]
        if mask is None:
            pixels[:, :, columns] = transform(plane)
        elif mask.any():
            pixels[:, :, columns][mask] = transform(plane[mask])
    return pixels


def _selection_windows(selection, window: Rect, step: int):
    """`(mask, coverage)` of `selection` over `window`, stepped, at most one
    of them set: `coverage` for a feathered selection, `mask` for a hard one."""
    mask = coverage = None
    if selection is not None and selection.coverage is not None:
        coverage = selection.coverage_window(window, step=step)
    elif selection is not None:
        mask = selection.window(window, step=step)
    return mask, coverage


def _stand_ins(
    document, preview: Preview, rect: Rect, step: int, *, indexed: bool, frame=None
):
    """Every layer cropped to `rect` (and stepped), with the previewed layer's
    window swapped in, plus the size they share.

    With `frame`, a layer uid, only that layer, made visible, opaque and
    Normal: Frame View shows a layer's content, not its contribution to a
    composite, and those three are what let `flatten_*`'s single-plain-layer
    short-circuit hand its pixels back verbatim."""
    window = Rect(rect.x, rect.y, rect.w, rect.h)
    # A WindowPreview already applies selection coverage inside its render.
    transform_selection = None
    stand_ins = []
    out_size = Size(0, 0)
    for layer in document.layers:
        if frame is not None and layer.uid != frame:
            continue
        pixels = layer.pixels[window.slices()]
        if step > 1:
            pixels = pixels[::step, ::step]
        out_size = Size(pixels.shape[1], pixels.shape[0])
        part = _part_for(preview, layer.uid)
        if isinstance(part, WindowPreview):
            pixels = _active_window(part, pixels, None, None, window, step)
        elif not indexed and isinstance(part, TransformPreview):
            if transform_selection is None:
                transform_selection = _selection_windows(preview.selection, window, step)
            mask, coverage = transform_selection
            pixels = _active_window(part, pixels, mask, coverage, window, step)
        elif step > 1:
            # Flattening reads these, and a non-contiguous stride view is
            # slower to read than the copy is to make.
            pixels = np.ascontiguousarray(pixels)
        if frame is not None:
            stand_ins.append(
                dataclasses.replace(
                    layer,
                    pixels=pixels,
                    visible=True,
                    opacity=1.0,
                    blend_mode=BlendMode.NORMAL,
                )
            )
        else:
            stand_ins.append(dataclasses.replace(layer, pixels=pixels))
    return stand_ins, out_size


def _layer_render(layer):
    """A pointwise `render` slicing `layer`'s pixels as they are."""

    def render(rect: Rect, step: int = 1) -> np.ndarray:
        pixels = layer.pixels[rect.slices()]
        return np.ascontiguousarray(pixels[::step, ::step]) if step > 1 else pixels

    return render


def state_preview(base) -> WindowPreview:
    """`base`'s active layer and palette shown in place of the real
    document's, for a stand-in document whose layers keep the real uids (a
    chain of edits run on a copy). Nothing is recomputed per paint."""
    layer = base.active_layer
    return WindowPreview(
        layer_uid=layer.uid,
        render=_layer_render(layer),
        selection=base.selection,
        pointwise=True,
        palette=base.palette,
    )


def rebased(spec: Preview, base) -> WindowPreview:
    """`spec`, built against the stand-in document `base`, as a preview of the
    real one: the active layer shows what `spec` makes of `base`'s active
    layer, and an indexed composite expands through `base`'s previewed palette.

    For a step part-way down a chain, whose dialog sees the state the earlier
    steps leave rather than the document itself. `base` keeps the real
    layers' uids, so the canvas swaps the result into the right layer.
    """
    layer = base.active_layer
    if isinstance(spec, WindowPreview):
        # Its render already reads `base`, the document it was built against.
        palette = spec.palette if spec.palette is not None else base.palette
        return dataclasses.replace(spec, palette=palette)
    if base.palette is not None:
        palette = previewed_palette(base.palette, spec.transform, spec.alpha_transform)
        return WindowPreview(
            layer_uid=layer.uid,
            render=_layer_render(layer),
            selection=spec.selection,
            pointwise=True,
            palette=palette,
        )

    def render(rect: Rect, step: int = 1) -> np.ndarray:
        window = Rect(rect.x, rect.y, rect.w, rect.h)
        pixels = layer.pixels[window.slices()]
        if step > 1:
            pixels = pixels[::step, ::step]
        mask, coverage = _selection_windows(spec.selection, window, step)
        return _active_window(spec, pixels, mask, coverage, window, step)

    return WindowPreview(
        layer_uid=layer.uid, render=render, selection=spec.selection, pointwise=True
    )


def previewed_indices(
    document, preview: Preview, rect: Rect, *, step: int = 1, frame=None
) -> tuple[np.ndarray, Palette]:
    """The index composite an indexed `document` would show over `rect` with
    `preview` applied, and the palette to expand it through.

    A `TransformPreview` leaves every layer's indices alone and edits the
    palette; a `WindowPreview` swaps the active layer's window for what its
    `render` returns and keeps the document's palette, or its own `palette`
    when it carries one. Either way the whole stack is flattened, for the
    reason the module docstring gives, unless `frame` names one layer to show
    alone (see the module docstring).
    """
    palette = document.palette
    if isinstance(preview, TransformPreview):
        palette = previewed_palette(palette, preview.transform, preview.alpha_transform)
    elif preview.palette is not None:
        palette = preview.palette
    stand_ins, out_size = _stand_ins(
        document, preview, rect, step, indexed=True, frame=frame
    )
    groups = document.layer_groups if frame is None else ()
    return flatten_indices(stand_ins, out_size, palette, groups=groups), palette


def previewed_window(
    document, preview: Preview, rect: Rect, *, step: int = 1, frame=None
) -> np.ndarray:
    """The straight-RGBA composite `document` would show over `rect` with
    `preview` applied, `(rect.h, rect.w, 4)` at the default `step`.
    Truecolour documents only; `previewed_indices` is the indexed one.

    **`step` subsamples the layers before flattening**, for the case below
    1:1 where the whole document is on screen and the exposed rect therefore
    buys nothing. It is a real approximation and not a free one: the
    transform has to run on straight RGB before premultiplication, so
    reaching proxy cost means sampling down first, and sample-then-transform
    is not the same function as transform-then-average. They differ visibly
    at a hard clip point. The alternative, transforming at full resolution
    and letting Qt reduce afterwards, is exact and was measured at 79 ms plus
    223 ms for a 5000x5000 document, which is straight over the frame budget.
    At or above 1:1 `step` is 1 and the preview is exact.

    **It crops, then flattens at window size**, rather than handing
    `flatten_rgba` a rect and letting it read the full-size arrays: the
    transform would then have to run over every pixel of the document to feed
    a composite of a few thousand. Cropping first is what bounds the cost by
    what is on screen.

    The stand-in layers are built with `dataclasses.replace`, which passes
    every other field back through `__init__`, so `uid`, `visible`, `opacity`
    and `blend_mode` all survive verbatim. Carrying those three scalars is
    load-bearing rather than tidy: drop them and the blend path, or
    `flatten`'s single-plain-layer short-circuit, answers differently from the
    real composite. Group links also survive so that the whole-stack preview
    composites with the same groups as the committed layers.

    **Straight RGBA out, never premultiplied.** A straight-RGB transform
    applied to premultiplied channels is exact only where alpha is 0 or 255;
    on a soft-edged image it is visibly wrong at every anti-aliased edge and
    reads as an anti-aliasing artifact rather than as a bug. The caller packs
    afterwards, matching the order the committed path uses.

    **A spatial `WindowPreview` is rendered at full resolution and then
    stepped**, never rendered from stepped input: a blur radius is in document
    pixels, so subsampling first would change the result rather than
    approximate it. `render` is asked for `rect` itself, so at a large step the
    caller is expected to hand in a `render` that crops a cached full-size
    result. A `pointwise` one is asked for the step instead, which gives the
    same bytes without the full render.

    `frame` names one layer to show alone, as Frame View does (see the module
    docstring).
    """
    stand_ins, out_size = _stand_ins(
        document, preview, rect, step, indexed=False, frame=frame
    )
    groups = document.layer_groups if frame is None else ()
    return flatten_rgba(stand_ins, out_size, groups=groups)
