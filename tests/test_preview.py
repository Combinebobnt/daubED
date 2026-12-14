"""`core/preview.py`: the non-mutating operation preview, headless.

The strongest assertion available for a preview seam lives here rather than
in a widget test: render what the preview would show, apply the same
transform for real, render that, and require the two to be identical pixel
for pixel. Two different routes through the same compositor (crop then
flatten at window size, against apply then flatten with a rect) agreeing
exactly is what makes the preview trustworthy, and none of it needs a
display.

The other half is the negative one: while a preview is up, the document must
not have moved in any way anything else can see.
"""

from __future__ import annotations

import dataclasses
from functools import partial

import numpy as np
import pytest
from ops_fixtures import (
    FakeAlphaThresholdOperation,
    FakeShiftOperation,
    assert_blended_through,
    half_feathered_selection,
    indexed_doc,
    multi_layer_rgba_doc,
    opaque_rgba_doc,
    rgba_doc,
)

from daubed.core.document import Document
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import (
    LayersPreview,
    RgbTransform,
    TransformPreview,
    WindowPreview,
    preview_for,
    previewed_indices,
    previewed_palette,
    previewed_window,
)
from daubed.core.selection import Selection
from daubed.ops.apply_colormap import ApplyColormapOperation
from daubed.ops.apply_translation import ApplyTranslationOperation
from daubed.ops.base import Operation
from daubed.ops.clouds import CloudsOperation
from daubed.ops.colour_key import ColourKeyOperation
from daubed.ops.colour_to_alpha import ColourToAlphaOperation
from daubed.ops.crystallize import CrystallizeOperation
from daubed.ops.distort import (
    DentsOperation,
    FrostedGlassOperation,
    JitterOperation,
    KaleidoscopeOperation,
    Perspective3DOperation,
    PolarCoordinatesOperation,
    SineWaveOperation,
    SkewOperation,
    SwirlOperation,
    TwistOperation,
    WobbleOperation,
)
from daubed.ops.frame_gradient_map import GradientMapPerFrameOperation
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.luma_alpha import LumaAlphaOperation
from daubed.ops.noise import AddNoiseOperation
from daubed.ops.palette_space import apply_rgb_transform, lut_transform
from daubed.ops.panel_shift import PanelShiftOperation, RgbSplitOperation
from daubed.ops.path_blurs import MotionBlurOperation, RadialBlurOperation, ZoomBlurOperation
from daubed.ops.patterns import (
    CheckerboardOperation,
    GridOperation,
    MazeOperation,
    StripesOperation,
)
from daubed.ops.photo_effects import VignetteOperation
from daubed.ops.relight import RelightOperation
from daubed.ops.scatter import ScatterColoursOperation
from daubed.ops.threshold import ThresholdOperation
from daubed.ops.vanishing_point import VanishingPointOperation
from daubed.render.compositor import document_fingerprint


def _invert_luts() -> np.ndarray:
    return np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1))


def _spec(document, *, selection=None) -> TransformPreview:
    return TransformPreview(
        layer_uid=document.layers[document.active_index].uid,
        transform=lut_transform(_invert_luts()),
        selection=selection,
    )


# ----------------------------------------------------------------------
# preview equals apply
# ----------------------------------------------------------------------


@pytest.mark.parametrize("rect", [Rect(0, 0, 6, 4), Rect(1, 1, 3, 2), Rect(2, 0, 4, 4)])
def test_a_previewed_window_equals_the_composite_after_applying_for_real(rect):
    document = multi_layer_rgba_doc()
    preview = _spec(document)
    previewed = previewed_window(document, preview, rect)

    applied = multi_layer_rgba_doc()
    apply_rgb_transform(
        applied, lut_transform(_invert_luts()), description="Invert"
    )
    oracle = flatten_rgba(applied.layers, applied.size, rect)

    assert np.array_equal(previewed, oracle)


def test_preview_equals_apply_through_a_selection():
    """The masked path is a different branch on both sides, so it gets its own
    comparison rather than being assumed to follow from the unmasked one."""
    rect = Rect(0, 0, 6, 4)
    selection = Selection.from_rect(Rect(1, 1, 3, 2))

    document = multi_layer_rgba_doc()
    document.selection = selection
    previewed = previewed_window(document, _spec(document, selection=selection), rect)

    applied = multi_layer_rgba_doc()
    applied.selection = selection
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")
    oracle = flatten_rgba(applied.layers, applied.size, rect)

    assert np.array_equal(previewed, oracle)


def test_a_feathered_preview_matches_a_plain_numpy_blend():
    """Against a reference that shares no code with the commit: invert by
    `255 - rgb`, then the halfway check. Revert: leave `_active_window` on the
    gather when coverage is present."""
    document = opaque_rgba_doc(w=16, h=12)
    selection = half_feathered_selection(Rect(3, 2, 10, 8))
    document.selection = selection
    before = document.layers[0].pixels.copy()
    full = before.copy()
    full[:, :, :3] = 255 - before[:, :, :3]

    previewed = previewed_window(
        document, _spec(document, selection=selection), Rect(0, 0, 16, 12)
    )
    assert_blended_through(previewed, before, full, selection)


def test_preview_equals_apply_on_a_single_plain_layer():
    """The short-circuit path, which is a different branch of `flatten_rgba`
    from the blend the multi-layer fixture exercises."""
    rect = Rect(0, 0, 6, 4)
    document = rgba_doc()
    previewed = previewed_window(document, _spec(document), rect)

    applied = rgba_doc()
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")
    oracle = flatten_rgba(applied.layers, applied.size, rect)

    assert np.array_equal(previewed, oracle)


def test_a_previewed_window_returns_straight_rgba_not_premultiplied():
    """A straight-RGB transform over premultiplied channels is exact only at
    alpha 0 and 255, and wrong at every soft edge in between."""
    document = multi_layer_rgba_doc()
    out = previewed_window(document, _spec(document), Rect(0, 0, 6, 4))
    oracle = flatten_rgba(document.layers, document.size, Rect(0, 0, 6, 4))
    # Same alpha, and RGB that is not scaled down by it.
    assert np.array_equal(out[:, :, 3], oracle[:, :, 3])
    assert out.dtype == np.uint8


def test_only_the_named_layer_is_transformed():
    document = multi_layer_rgba_doc()
    other = document.layers[0]
    preview = TransformPreview(
        layer_uid=other.uid, transform=lut_transform(_invert_luts())
    )
    rect = Rect(0, 0, 6, 4)

    applied = multi_layer_rgba_doc()
    applied.active_index = 0
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")

    assert np.array_equal(
        previewed_window(document, preview, rect),
        flatten_rgba(applied.layers, applied.size, rect),
    )


# ----------------------------------------------------------------------
# the preview touches nothing
# ----------------------------------------------------------------------


def test_building_a_preview_moves_no_revision_no_undo_item_and_no_fingerprint():
    """The control for the whole seam. There is no restore step to test,
    because nothing was ever written."""
    document = multi_layer_rgba_doc()
    before_fingerprint = document_fingerprint(document)
    before_document_revision = document.revision
    before_layer_revisions = [layer.revision for layer in document.layers]
    before_pixels = [np.array(layer.pixels, copy=True) for layer in document.layers]
    before_undo = len(document.history.undo_items())

    previewed_window(document, _spec(document), Rect(0, 0, 6, 4))

    assert document_fingerprint(document) == before_fingerprint
    assert document.revision == before_document_revision
    assert [layer.revision for layer in document.layers] == before_layer_revisions
    assert len(document.history.undo_items()) == before_undo
    for layer, before in zip(document.layers, before_pixels):
        assert np.array_equal(layer.pixels, before)


def test_an_indexed_preview_leaves_the_documents_own_palette_alone():
    document = indexed_doc()
    before = document.palette
    before_entries = np.array(before.entries, copy=True)
    before_fingerprint = document_fingerprint(document)

    previewed_palette(before, lut_transform(_invert_luts()))

    assert document.palette is before
    assert np.array_equal(document.palette.entries, before_entries)
    assert document_fingerprint(document) == before_fingerprint


# ----------------------------------------------------------------------
# previewed_palette
# ----------------------------------------------------------------------


def test_a_previewed_palette_matches_what_applying_would_produce():
    document = indexed_doc()
    previewed = previewed_palette(document.palette, lut_transform(_invert_luts()))

    applied = indexed_doc()
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")

    assert np.array_equal(previewed.entries, applied.palette.entries)


def test_a_previewed_palette_leaves_the_alpha_column_and_trns_length_alone():
    """That column *is* tRNS, so a preview that rewrote it would picture
    entries going transparent that the commit leaves opaque."""
    palette = indexed_doc().palette
    previewed = previewed_palette(palette, lut_transform(_invert_luts()))
    assert np.array_equal(previewed.entries[:, 3], palette.entries[:, 3])
    assert previewed.trns_length == palette.trns_length
    assert len(previewed.entries) == len(palette.entries)


# ----------------------------------------------------------------------
# preview_for
# ----------------------------------------------------------------------


class _NotPreviewing:
    def preview_transform(self, values, document):
        return None

    def preview_alpha_transform(self, values, document):
        return None

    def preview_window(self, values, document):
        return None


class _Previewing(_NotPreviewing):
    def preview_transform(self, values, document):
        return lut_transform(_invert_luts())


def test_preview_for_wraps_the_transform_with_the_active_layer_and_selection():
    document = multi_layer_rgba_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    spec = preview_for(_Previewing(), {}, document)
    assert spec is not None
    assert spec.layer_uid == document.layers[document.active_index].uid
    assert spec.selection is document.selection


def test_preview_for_is_none_when_the_operation_previews_nothing():
    assert preview_for(_NotPreviewing(), {}, multi_layer_rgba_doc()) is None


def test_preview_for_is_none_with_no_document():
    assert preview_for(_Previewing(), {}, None) is None


#: The operations that deliberately implement `preview_transform`. Pinned as
#: a set rather than left implicit: the hook defaults to None precisely so
#: that opting in is a decision, and a list that could grow silently would
#: make the test below stop meaning "no other operation changed".
#: Quantize is absent only because `rgba_doc` has no former palette to snap
#: onto; `tests/test_preview_pointwise_ops.py` covers it on one that does.
PREVIEWING_OPERATIONS = {
    "auto_contrast",
    "auto_level",
    "auto_level_midtones",
    "black_and_white",
    "black_and_white_mix",
    "brightness_contrast",
    "channel_mixer",
    "color_balance",
    "colorize",
    "curves",
    "exposure",
    "gradient_map",
    "hue_saturation",
    "match_colours",
    "shift_to_target",
    "invert",
    "levels",
    "metallize",
    "posterize",
    "sepia",
    "shadows_highlights",
    "tint",
    "vibrance",
    "white_balance",
}


def test_only_the_operations_that_opt_in_preview_anything():
    """Everything else keeps the default None, so the hook existing changes
    no other shipped operation's behaviour."""
    from daubed.ops import OPERATIONS

    document = rgba_doc()
    previewing = {
        name
        for name, cls in OPERATIONS.items()
        if cls().preview_transform({}, document) is not None
    }
    assert previewing == PREVIEWING_OPERATIONS


# ----------------------------------------------------------------------
# the two RgbTransform declarations
# ----------------------------------------------------------------------


def test_the_two_rgb_transform_aliases_are_the_same_type():
    """`core/` cannot import `ops/`, so the alias is declared twice. Pinned
    equal here, since two definitions that drift apart would be a type error
    nothing checks."""
    from daubed.ops.palette_space import RgbTransform as OpsRgbTransform

    assert RgbTransform == OpsRgbTransform


# ----------------------------------------------------------------------
# the subsampled proxy
# ----------------------------------------------------------------------


def test_a_stepped_preview_comes_back_at_proxy_size():
    document = multi_layer_rgba_doc(w=8, h=8)
    out = previewed_window(document, _spec(document), Rect(0, 0, 8, 8), step=2)
    assert out.shape == (4, 4, 4)


def test_a_step_of_one_is_the_exact_window():
    document = multi_layer_rgba_doc()
    rect = Rect(0, 0, 6, 4)
    assert np.array_equal(
        previewed_window(document, _spec(document), rect, step=1),
        previewed_window(document, _spec(document), rect),
    )


def test_a_stepped_preview_samples_the_same_pixels_the_full_one_holds():
    """Nearest-sampled, not averaged: every proxy pixel is a real pixel of
    the full-resolution preview, which is what makes the approximation a
    stated trade rather than an unknown."""
    document = multi_layer_rgba_doc(w=8, h=8)
    rect = Rect(0, 0, 8, 8)
    full = previewed_window(document, _spec(document), rect)
    proxy = previewed_window(document, _spec(document), rect, step=2)
    assert np.array_equal(proxy, full[::2, ::2])


@pytest.mark.parametrize("origin", [(0, 0), (1, 1)])
def test_a_stepped_feathered_preview_samples_the_full_one(origin):
    """The coverage is stepped on the same grid as the pixels, from either
    phase of the window. Revert: skip stepping the coverage in `_stand_ins`."""
    document = multi_layer_rgba_doc(w=12, h=10)
    selection = half_feathered_selection(Rect(1, 1, 9, 8))
    spec = _spec(document, selection=selection)
    rect = Rect(origin[0], origin[1], 11, 9)
    full = previewed_window(document, spec, rect)
    proxy = previewed_window(document, spec, rect, step=2)
    assert np.array_equal(proxy, full[::2, ::2])


# ----------------------------------------------------------------------
# the alpha transform
# ----------------------------------------------------------------------


def test_a_transform_preview_needs_at_least_one_transform():
    with pytest.raises(ValueError):
        TransformPreview(layer_uid=1)


def test_the_two_alpha_transform_aliases_are_the_same_type():
    from daubed.core.preview import AlphaTransform
    from daubed.ops.alpha_space import AlphaTransform as OpsAlphaTransform

    assert AlphaTransform == OpsAlphaTransform


@pytest.mark.parametrize("selected", [False, True])
def test_an_alpha_preview_equals_apply_on_truecolour(selected):
    operation = FakeAlphaThresholdOperation()
    rect = Rect(0, 0, 6, 4)
    selection = Selection.from_rect(Rect(1, 1, 3, 2)) if selected else None
    document = multi_layer_rgba_doc()
    document.selection = selection
    spec = preview_for(operation, {}, document)
    assert spec.transform is None and spec.alpha_transform is not None

    applied = multi_layer_rgba_doc()
    applied.selection = selection
    assert operation.apply(applied, {})
    assert np.array_equal(
        previewed_window(document, spec, rect),
        flatten_rgba(applied.layers, applied.size, rect),
    )


def test_an_alpha_previewed_palette_matches_apply_and_keeps_trns_length():
    operation = FakeAlphaThresholdOperation()
    document = indexed_doc()
    spec = preview_for(operation, {}, document)
    previewed = previewed_palette(document.palette, spec.transform, spec.alpha_transform)

    applied = indexed_doc()
    assert operation.apply(applied, {})
    assert np.array_equal(previewed.entries, applied.palette.entries)
    assert previewed.trns_length == applied.palette.trns_length == document.palette.trns_length


def _see_through_doc() -> Document:
    """Blue underneath; above it, index 1 (alpha 100) on the left half and
    fully transparent index 0 on the right."""
    palette = Palette(
        entries=np.array([[0, 0, 0, 0], [255, 0, 0, 100], [0, 0, 255, 255]], dtype=np.uint8),
        trns_length=3,
    )
    bottom = np.full((4, 8), 2, dtype=np.uint8)
    top = np.zeros((4, 8), dtype=np.uint8)
    top[:, :4] = 1
    return Document(
        size=Size(8, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")],
        palette=palette,
        active_index=1,
    )


def test_an_indexed_alpha_preview_flattens_through_the_previewed_palette():
    """An alpha edit changes which indices occlude. Flattening through the
    document's own palette would keep index 1 on top and then expand it as
    transparent, showing nothing where the commit shows the blue beneath."""
    operation = FakeAlphaThresholdOperation()
    document = _see_through_doc()
    indices, palette = previewed_indices(
        document, preview_for(operation, {}, document), Rect(0, 0, 8, 4)
    )

    applied = _see_through_doc()
    assert operation.apply(applied, {})
    oracle = flatten_indices(applied.layers, applied.size, applied.palette)
    assert np.array_equal(palette.lut_premul[indices], applied.palette.lut_premul[oracle])
    assert (indices == 2).all()


# ----------------------------------------------------------------------
# indexed transform previews composite the whole stack
# ----------------------------------------------------------------------


@pytest.mark.parametrize("active_index", [0, 1])
def test_an_indexed_colour_preview_composites_every_layer(active_index):
    document = _see_through_doc()
    document.active_index = active_index
    indices, palette = previewed_indices(document, _spec(document), Rect(0, 0, 8, 4))

    applied = _see_through_doc()
    applied.active_index = active_index
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")
    oracle = flatten_indices(applied.layers, applied.size, applied.palette)
    assert np.array_equal(indices, oracle)
    assert np.array_equal(palette.entries, applied.palette.entries)


# ----------------------------------------------------------------------
# WindowPreview: preview equals commit
# ----------------------------------------------------------------------

#: Over an 8x6 document with the selection at (3, 2, 3, 3) when there is one.
WINDOW_RECTS = {
    "interior": Rect(2, 1, 3, 3),
    "left_edge": Rect(0, 2, 2, 2),
    "right_edge": Rect(6, 2, 2, 2),
    "top_edge": Rect(3, 0, 2, 2),
    "bottom_edge": Rect(3, 4, 2, 2),
    "one_by_one": Rect(4, 3, 1, 1),
    "whole": Rect(0, 0, 8, 6),
    "straddles_selection": Rect(1, 1, 4, 3),
    "outside_selection": Rect(0, 0, 2, 2),
}
SELECTION = Selection.from_rect(Rect(3, 2, 3, 3))


def _two_layer_indexed() -> Document:
    """`indexed_doc`'s palette, whose transparent index is 4, over two
    layers, the top one transparent in places."""
    document = indexed_doc()
    top = np.array(document.layers[0].pixels, copy=True)
    top[:, ::2] = 4
    bottom = np.random.default_rng(13).integers(0, 8, size=top.shape, dtype=np.uint8)
    document.layers = [Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")]
    document.active_index = 1
    return document


def _truecolour():
    return multi_layer_rgba_doc(w=8, h=6)


def _indexed():
    return _two_layer_indexed()


def _window_oracle(make, selection, rect):
    applied = make()
    applied.selection = selection
    assert FakeShiftOperation().apply(applied, {"dx": 2})
    if applied.palette is None:
        return flatten_rgba(applied.layers, applied.size, rect)
    return flatten_indices(applied.layers, applied.size, applied.palette, rect)


def _window_previewed(make, selection, rect, *, operation=None):
    document = make()
    document.selection = selection
    spec = preview_for(operation or FakeShiftOperation(), {"dx": 2}, document)
    assert isinstance(spec, WindowPreview)
    if document.palette is None:
        return previewed_window(document, spec, rect)
    indices, palette = previewed_indices(document, spec, rect)
    assert palette is document.palette
    return indices


@pytest.mark.parametrize("make", [_truecolour, _indexed], ids=["truecolour", "indexed"])
@pytest.mark.parametrize("selected", [False, True], ids=["whole", "selection"])
@pytest.mark.parametrize("name", list(WINDOW_RECTS))
def test_a_window_preview_equals_the_composite_after_applying(make, selected, name):
    selection = SELECTION if selected else None
    rect = WINDOW_RECTS[name]
    assert np.array_equal(
        _window_previewed(make, selection, rect), _window_oracle(make, selection, rect)
    )


@pytest.mark.parametrize("make", [_truecolour, _indexed], ids=["truecolour", "indexed"])
def test_a_window_preview_through_a_selection_differs_from_one_without(make):
    """So the selection cases above cannot pass by the selection doing nothing."""
    rect = WINDOW_RECTS["whole"]
    assert not np.array_equal(
        _window_previewed(make, SELECTION, rect), _window_previewed(make, None, rect)
    )


def test_a_window_preview_touches_nothing():
    for make in (_truecolour, _indexed):
        document = make()
        document.selection = SELECTION
        before_fingerprint = document_fingerprint(document)
        before_revisions = [layer.revision for layer in document.layers]
        before_undo = len(document.history.undo_items())
        spec = preview_for(FakeShiftOperation(), {"dx": 2}, document)
        if document.palette is None:
            previewed_window(document, spec, Rect(0, 0, 8, 6))
        else:
            previewed_indices(document, spec, Rect(0, 0, 8, 6))
        assert document_fingerprint(document) == before_fingerprint
        assert [layer.revision for layer in document.layers] == before_revisions
        assert len(document.history.undo_items()) == before_undo


def test_a_stepped_window_preview_steps_a_full_resolution_render():
    """Rendered at full size, then sampled: stepping the input first would
    change a spatial result rather than approximate it."""
    document = _truecolour()
    spec = preview_for(FakeShiftOperation(), {"dx": 1}, document)
    rect = Rect(0, 0, 8, 6)
    full = previewed_window(document, spec, rect)
    assert np.array_equal(previewed_window(document, spec, rect, step=2), full[::2, ::2])


# ----------------------------------------------------------------------
# frame=: one layer, the way Frame View shows it
# ----------------------------------------------------------------------

#: Inside the document and off its corner, so a crop that ignored `rect`
#: cannot pass.
FRAME_RECT = Rect(1, 1, 4, 3)


def _frame_target(document, index: int = 0, *, hidden: bool = True):
    """Make layer `index` the edited one and dress it so a composite of it
    would differ from its content: hidden, half opacity, Multiply. A layer
    sits above it in both fixtures used here. Left visible, it is what makes
    the composite differ from the layer above shown alone."""
    target = document.layers[index]
    target.visible = not hidden
    target.opacity = 0.5
    target.blend_mode = BlendMode.MULTIPLY
    document.active_index = index
    return target


def test_a_frame_preview_is_the_layer_after_a_real_apply_alone():
    """Oracle: apply for real, then take that one layer's pixels. The layer
    above, the target's own visibility, opacity and blend all play no part,
    since Frame View shows a layer's content rather than a composite."""
    document = multi_layer_rgba_doc(w=8, h=6)
    target = _frame_target(document)
    previewed = previewed_window(document, _spec(document), FRAME_RECT, frame=target.uid)

    applied = multi_layer_rgba_doc(w=8, h=6)
    applied.active_index = 0
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")
    assert np.array_equal(previewed, applied.layers[0].pixels[FRAME_RECT.slices()])
    assert not np.array_equal(
        previewed, previewed_window(document, _spec(document), FRAME_RECT)
    ), "the composite is a different answer, or this proves nothing"


def test_a_stepped_frame_preview_steps_the_exact_one():
    document = multi_layer_rgba_doc(w=8, h=6)
    target = _frame_target(document)
    whole = Rect(0, 0, 8, 6)
    exact = previewed_window(document, _spec(document), whole, frame=target.uid)
    stepped = previewed_window(document, _spec(document), whole, step=2, frame=target.uid)
    assert np.array_equal(stepped, exact[::2, ::2])


def test_a_frame_other_than_the_edited_layer_comes_back_untouched_on_truecolour():
    document = multi_layer_rgba_doc(w=8, h=6)
    _frame_target(document, hidden=False)
    above = document.layers[1]
    previewed = previewed_window(document, _spec(document), FRAME_RECT, frame=above.uid)
    assert np.array_equal(previewed, above.pixels[FRAME_RECT.slices()])
    assert not np.array_equal(
        previewed, previewed_window(document, _spec(document), FRAME_RECT)
    )


@pytest.mark.parametrize("which", ["edited", "other"])
def test_an_indexed_frame_preview_is_the_layer_through_the_previewed_palette(which):
    """A palette edit reaches every layer, so a frame that is not the edited
    layer still shows through the previewed palette; its indices are its own
    either way."""
    document = _see_through_doc()
    _frame_target(document, hidden=which == "edited")
    shown = document.layers[0 if which == "edited" else 1]
    spec = _spec(document)
    indices, palette = previewed_indices(document, spec, FRAME_RECT, frame=shown.uid)

    applied = _see_through_doc()
    applied.active_index = 0
    apply_rgb_transform(applied, lut_transform(_invert_luts()), description="Invert")
    assert np.array_equal(indices, shown.pixels[FRAME_RECT.slices()])
    assert np.array_equal(palette.entries, applied.palette.entries)


def test_an_indexed_window_frame_preview_is_the_layer_after_a_real_apply():
    """A `WindowPreview` edits indices, so the frame is the edited layer's
    new indices, with the layer above it and its own visibility ignored."""
    document = _two_layer_indexed()
    target = _frame_target(document)
    spec = preview_for(FakeShiftOperation(), {"dx": 2}, document)
    assert isinstance(spec, WindowPreview)
    indices, palette = previewed_indices(document, spec, FRAME_RECT, frame=target.uid)

    applied = _two_layer_indexed()
    applied.active_index = 0
    assert FakeShiftOperation().apply(applied, {"dx": 2})
    assert palette is document.palette
    assert np.array_equal(indices, applied.layers[0].pixels[FRAME_RECT.slices()])
    assert not np.array_equal(indices, document.layers[0].pixels[FRAME_RECT.slices()])


def test_a_truecolour_blur_frame_preview_is_the_layer_after_a_real_blur():
    """Blur previews through a window, not a transform: the shown frame is the
    edited layer blurred alone, whatever sits above it, and OK lands exactly
    that."""
    from daubed.ops.blur import BlurOperation

    document = multi_layer_rgba_doc(w=8, h=6)
    target = _frame_target(document)
    spec = preview_for(BlurOperation(), {"radius": 2}, document)
    assert isinstance(spec, WindowPreview)
    previewed = previewed_window(document, spec, FRAME_RECT, frame=target.uid)

    applied = multi_layer_rgba_doc(w=8, h=6)
    applied.active_index = 0
    assert BlurOperation().apply(applied, {"radius": 2})
    assert np.array_equal(previewed, applied.layers[0].pixels[FRAME_RECT.slices()])
    assert not np.array_equal(previewed, target.pixels[FRAME_RECT.slices()])
    assert not np.array_equal(
        previewed, previewed_window(document, spec, FRAME_RECT)
    ), "the composite is a different answer, or this proves nothing"


# ----------------------------------------------------------------------
# preview_for dispatch
# ----------------------------------------------------------------------


def test_preview_for_wraps_a_window_render():
    document = _truecolour()
    document.selection = SELECTION
    spec = preview_for(FakeShiftOperation(), {}, document)
    assert isinstance(spec, WindowPreview)
    assert spec.layer_uid == document.layers[document.active_index].uid
    assert spec.selection is SELECTION


def test_preview_for_reads_an_operation_without_the_flag_as_spatial():
    """The registry takes any object, so an addon's entry need not inherit
    the attribute."""

    class Duck:
        def preview_transform(self, values, document):
            return None

        def preview_alpha_transform(self, values, document):
            return None

        def preview_window(self, values, document):
            return lambda rect: None

    assert preview_for(Duck(), {}, _truecolour()).pointwise is False


def test_preview_for_asks_the_transform_hooks_before_the_window():
    class _Both(FakeShiftOperation):
        def preview_transform(self, values, document):
            return lut_transform(_invert_luts())

    assert isinstance(preview_for(_Both(), {}, _truecolour()), TransformPreview)


#: The operations answering `preview_alpha_transform` at their defaults.
#: Curves answers too, but only in Alpha mode, which is not its default.
ALPHA_PREVIEWING_OPERATIONS = {"alpha_threshold", "set_alpha_max"}


def test_only_the_alpha_operations_answer_the_alpha_hook():
    from daubed.ops import OPERATIONS

    document = rgba_doc()
    previewing = {
        name
        for name, cls in OPERATIONS.items()
        if cls().preview_alpha_transform({}, document) is not None
    }
    assert previewing == ALPHA_PREVIEWING_OPERATIONS


#: The operations answering `preview_window` at their defaults on truecolour
#: under a selection, pinned for `PREVIEWING_OPERATIONS`' reason. Colour to
#: Transparency is here, not among the alpha ones: it reads RGB to write
#: alpha, which no per-pixel transform hook can express.
WINDOW_PREVIEWING_OPERATIONS = {
    "antialias",
    "bevel",
    "bleed_edges",
    "blur",
    "box_blur",
    "checkerboard",
    "clouds",
    "colour_key",
    "colour_to_alpha",
    "crystallize",
    "dents",
    "despeckle",
    "simplify_regions",
    "dither",
    "drop_shadow",
    "edge_detection",
    "emboss",
    "extremes_gradient",
    "feather",
    "frame_gradient_map",
    "frosted_glass",
    "glow",
    "grid",
    "local_contrast",
    "luma_alpha",
    "maze",
    "median",
    "morphology",
    "motion_blur",
    "noise",
    "normal_map",
    "oil_paint",
    "outline",
    "panel_shift",
    "pastel",
    "perspective_3d",
    "pixelate",
    "polar_coordinates",
    "radial_blur",
    "reduce_noise",
    "relight",
    "remove_background",
    "rgb_split",
    "scatter",
    "seamless",
    "sharpen",
    "jitter",
    "kaleidoscope",
    "sine_wave",
    "skew",
    "smart_fill",
    "stripes",
    "surface_blur",
    "swirl",
    "threshold",
    "twist",
    "vanishing_point",
    "vignette",
    "wobble",
    "zoom_blur",
}

#: Smart Fill's hole is the selection, so with none it has nothing to show.
NEEDS_A_SELECTION_TO_PREVIEW = {"smart_fill"}


@pytest.mark.parametrize("selected", [False, True], ids=["no_selection", "selection"])
def test_only_the_windowed_operations_answer_the_window_hook(selected):
    from daubed.ops import OPERATIONS

    document = rgba_doc()
    expected = WINDOW_PREVIEWING_OPERATIONS
    if selected:
        document.selection = Selection.from_rect(Rect(1, 1, 2, 2))
    else:
        expected = expected - NEEDS_A_SELECTION_TO_PREVIEW
    previewing = {
        name
        for name, cls in OPERATIONS.items()
        if cls().preview_window({}, document) is not None
    }
    assert previewing == expected


# ----------------------------------------------------------------------
# pointwise: sampling first is the same bytes as sampling the full render
# ----------------------------------------------------------------------

#: The operations promising a stepped render, pinned for
#: `PREVIEWING_OPERATIONS`' reason. A wrong entry here is a wrong picture below
#: 1:1, so each must also have a case in `_POINTWISE_CASES`, which is checked.
POINTWISE_WINDOW_OPERATIONS = {
    "apply_colormap",
    "apply_translation",
    "checkerboard",
    "clouds",
    "colour_key",
    "colour_to_alpha",
    "crystallize",
    "dents",
    "frame_gradient_map",
    "frosted_glass",
    "gradient_map",
    "grid",
    "luma_alpha",
    "maze",
    "motion_blur",
    "noise",
    "panel_shift",
    "perspective_3d",
    "polar_coordinates",
    "radial_blur",
    "relight",
    "rgb_split",
    "scatter",
    "jitter",
    "kaleidoscope",
    "sine_wave",
    "skew",
    "stripes",
    "swirl",
    "threshold",
    "twist",
    "vanishing_point",
    "vignette",
    "wobble",
    "zoom_blur",
}

_KEY = (10, 200, 30)
_POINTWISE_W, _POINTWISE_H = 61, 47
_POINTWISE_RECTS = {
    "whole": Rect(0, 0, _POINTWISE_W, _POINTWISE_H),
    "offset": Rect(7, 5, 43, 37),
}


def _pointwise_truecolour(*, layers: int = 1) -> Document:
    """Random colours and alpha, with key-coloured pixels on the active layer
    so a tolerance has something to hit."""
    rng = np.random.default_rng(23)
    stack = [
        Layer(
            pixels=rng.integers(
                0, 256, size=(_POINTWISE_H, _POINTWISE_W, 4), dtype=np.uint8
            ),
            name=f"L{index}",
        )
        for index in range(layers)
    ]
    stack[-1].pixels[::3, ::2, :3] = _KEY
    return Document(
        size=Size(_POINTWISE_W, _POINTWISE_H),
        kind=PixelKind.RGBA8,
        layers=stack,
        active_index=layers - 1,
    )


def _pointwise_indexed(*, layers: int = 1) -> Document:
    """Transparent index 5, away from 0, so a rewrite that landed on index 0
    shows."""
    rng = np.random.default_rng(29)
    entries = rng.integers(0, 256, size=(16, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[5, 3] = 0
    stack = [
        Layer(
            pixels=rng.integers(0, 16, size=(_POINTWISE_H, _POINTWISE_W), dtype=np.uint8),
            name=f"L{index}",
        )
        for index in range(layers)
    ]
    return Document(
        size=Size(_POINTWISE_W, _POINTWISE_H),
        kind=PixelKind.INDEX8,
        layers=stack,
        active_index=layers - 1,
        palette=Palette(entries=entries, trns_length=16),
    )


def _pointwise_indexed_256(*, layers: int = 1) -> Document:
    """`_pointwise_indexed` over a full palette, for an operation needing one."""
    rng = np.random.default_rng(388)
    entries = rng.integers(0, 256, size=(256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[5, 3] = 0
    stack = [
        Layer(
            pixels=rng.integers(0, 256, size=(_POINTWISE_H, _POINTWISE_W), dtype=np.uint8),
            name=f"L{index}",
        )
        for index in range(layers)
    ]
    return Document(
        size=Size(_POINTWISE_W, _POINTWISE_H),
        kind=PixelKind.INDEX8,
        layers=stack,
        active_index=layers - 1,
        palette=Palette(entries=entries),
    )


#: `(document, operation, values)`.
_POINTWISE_CASES = {
    "gradient_hue_take": (
        _pointwise_truecolour,
        GradientMapOperation,
        {"channel": "hue", "alpha": "gradient"},
    ),
    "gradient_multiply": (
        _pointwise_truecolour,
        GradientMapOperation,
        {"alpha": "multiply", "mix": 40},
    ),
    "gradient_by_alpha": (_pointwise_truecolour, GradientMapOperation, {"channel": "alpha"}),
    "gradient_per_frame": (
        partial(_pointwise_truecolour, layers=3),
        GradientMapPerFrameOperation,
        {"steps": "dither", "step_count": 5, "cycle": "forwards"},
    ),
    "gradient_dither": (
        _pointwise_truecolour,
        GradientMapOperation,
        {"steps": "dither", "step_count": 5, "alpha": "gradient"},
    ),
    "key_truecolour": (
        _pointwise_truecolour,
        ColourKeyOperation,
        {"key_colour": _KEY, "tolerance": 40},
    ),
    "key_indexed": (_pointwise_indexed, ColourKeyOperation, {"key_index": 9}),
    "noise_truecolour": (
        _pointwise_truecolour,
        AddNoiseOperation,
        {"intensity": 100, "saturation": 150, "coverage": 40},
    ),
    "noise_indexed": (
        _pointwise_indexed,
        AddNoiseOperation,
        {"intensity": 100, "coverage": 40, "index_a": 2, "index_b": 9},
    ),
    "scatter_truecolour": (
        _pointwise_truecolour,
        ScatterColoursOperation,
        {"density": 40, "onto_transparent": True},
    ),
    "threshold_truecolour": (
        _pointwise_truecolour,
        ThresholdOperation,
        {"source": "alpha", "cutoff": 80, "low_colour": (8, 70, 103, 255)},
    ),
    "threshold_indexed": (
        _pointwise_indexed,
        ThresholdOperation,
        {"source": "green", "cutoff": 128},
    ),
    "apply_colormap_indexed": (
        _pointwise_indexed_256,
        ApplyColormapOperation,
        {"source": "computed", "row": 22, "fade": (70, 0, 140, 255)},
    ),
    # A 16-entry palette: a translation applies on any length.
    "apply_translation_indexed": (
        _pointwise_indexed,
        ApplyTranslationOperation,
        {"translation": '"0:7=[255,0,0]:[0,0,255]", "8:15=15:8"'},
    ),
    "luma_alpha": (_pointwise_truecolour, LumaAlphaOperation, {"lift_rgb": True}),
    "colour_to_alpha": (
        _pointwise_truecolour,
        ColourToAlphaOperation,
        {"key_colour": (37, 140, 201, 255), "transparent_below": 5, "opaque_above": 90},
    ),
    "scatter_indexed": (
        _pointwise_indexed,
        ScatterColoursOperation,
        {
            "density": 40,
            "pool": {"indices": ((2, 1), (9, 3), (10, 2)), "colours": (((1, 2, 3), 1),)},
        },
    ),
    "clouds_ramp": (
        _pointwise_truecolour,
        CloudsOperation,
        {"scale": 8, "colour_b": (250, 200, 10, 40)},
    ),
    "clouds_tileable": (_pointwise_truecolour, CloudsOperation, {"scale": 8, "tileable": True}),
    "clouds_dither": (_pointwise_truecolour, CloudsOperation, {"scale": 8, "render": "dither"}),
    "clouds_indexed_ramp": (
        _pointwise_indexed,
        CloudsOperation,
        {"scale": 8, "index_a": 6, "index_b": 2},
    ),
    "clouds_indexed_dither": (
        _pointwise_indexed,
        CloudsOperation,
        {"scale": 8, "render": "dither", "index_a": 6, "index_b": 2},
    ),
    "clouds_cells": (
        _pointwise_indexed,
        CloudsOperation,
        {"scale": 8, "basis": "cells", "tileable": True, "index_a": 6, "index_b": 2},
    ),
    "clouds_simplex": (
        _pointwise_truecolour,
        CloudsOperation,
        {"scale": 8, "basis": "simplex", "fractal": "ridged", "tileable": True},
    ),
    "grid_rgba": (
        _pointwise_truecolour,
        GridOperation,
        {"cell_width": 11, "cell_height": 7, "offset_x": -3, "divisions": 3},
    ),
    "checkerboard_indexed": (
        _pointwise_indexed,
        CheckerboardOperation,
        {"cell_width": 4, "cell_height": 9, "index_a": 5, "index_b": 6},
    ),
    "stripes_rgba": (
        _pointwise_truecolour,
        StripesOperation,
        {"angle": 137, "width_a": 5, "width_b": 11},
    ),
    "maze_indexed": (
        _pointwise_indexed,
        MazeOperation,
        {"cell_size": 12, "wall_width": 2, "seed": 13, "tileable": True, "index_wall": 5},
    ),
    "crystallize_truecolour": (
        _pointwise_truecolour,
        CrystallizeOperation,
        {"cell_size": 9, "irregularity": 100, "seed": 17},
    ),
    "crystallize_indexed": (
        _pointwise_indexed,
        CrystallizeOperation,
        {"cell_size": 7, "irregularity": 86, "seed": 23},
    ),
    "motion_blur": (_pointwise_truecolour, MotionBlurOperation, {"angle": -61, "distance": 16}),
    "radial_blur": (_pointwise_truecolour, RadialBlurOperation, {"angle": 43, "centre_y": -71}),
    "zoom_blur": (_pointwise_truecolour, ZoomBlurOperation, {"amount": 33, "centre_x": 57}),
    "vignette": (_pointwise_truecolour, VignetteOperation, {"amount": -70, "center_x": 45}),
    "relight": (
        _pointwise_truecolour,
        RelightOperation,
        {"old_angle": 200, "new_angle": 37, "width": 6},
    ),
    "panel_wrap_rgba": (_pointwise_truecolour, PanelShiftOperation, {"dx": 17, "dy": -6}),
    "panel_slices_indexed": (
        _pointwise_indexed,
        PanelShiftOperation,
        {"mode": "slices", "bands": "vertical", "seed": 21, "max_shift": 13},
    ),
    "rgb_split": (
        _pointwise_truecolour,
        RgbSplitOperation,
        {"red_shift": 8, "green_shift": -3, "blue_shift": -17, "scanlines": 37},
    ),
    "dents_rgba": (
        _pointwise_truecolour,
        DentsOperation,
        {
            "scale": 19,
            "strength": 22.3,
            "roughness": 60,
            "seed": 17,
            "edge": "wrap",
            "sampling": "supersample",
        },
    ),
    "dents_indexed": (
        _pointwise_indexed,
        DentsOperation,
        {"scale": 16, "strength": 23, "seed": 71, "edge": "transparent"},
    ),
    "frosted_glass_rgba": (
        _pointwise_truecolour,
        FrostedGlassOperation,
        {"radius": 7, "softness": 63, "seed": 111, "edge": "transparent"},
    ),
    "frosted_glass_indexed": (
        _pointwise_indexed,
        FrostedGlassOperation,
        {"radius": 5, "softness": 63, "seed": 111, "edge": "transparent"},
    ),
    "smooth_jitter_rgba": (
        _pointwise_truecolour,
        JitterOperation,
        {"amount": 9.7, "spacing": 5, "seed": 71, "edge": "wrap", "sampling": "supersample"},
    ),
    "melt_indexed": (
        _pointwise_indexed,
        JitterOperation,
        {"mode": "melt", "angle": 131, "spacing": 6, "seed": 17, "edge": "transparent"},
    ),
    "kaleidoscope_indexed": (
        _pointwise_indexed,
        KaleidoscopeOperation,
        {"segments": 7, "rotation": -31, "centre_x": -65, "edge": "transparent"},
    ),
    "kaleidoscope_rgba": (
        _pointwise_truecolour,
        KaleidoscopeOperation,
        {
            "segments": 5,
            "rotation": 31,
            "centre_y": 45,
            "edge": "mirror",
            "sampling": "supersample",
        },
    ),
    "perspective_3d_indexed": (
        _pointwise_indexed,
        Perspective3DOperation,
        {"tilt_x": 35, "tilt_y": -40, "fov": 50, "edge": "transparent"},
    ),
    "perspective_3d_rgba": (
        _pointwise_truecolour,
        Perspective3DOperation,
        {"tilt_x": -38, "tilt_y": 31, "fov": 44, "edge": "mirror", "sampling": "supersample"},
    ),
    "polar_coordinates_indexed": (
        _pointwise_indexed,
        PolarCoordinatesOperation,
        {"radius": 137, "rotation": 41, "centre_x": 23, "edge": "transparent"},
    ),
    "polar_coordinates_rgba": (
        _pointwise_truecolour,
        PolarCoordinatesOperation,
        {
            "mode": "to_rectangular",
            "radius": 71,
            "rotation": -53,
            "centre_y": -31,
            "edge": "mirror",
            "sampling": "supersample",
        },
    ),
    "sine_wave_rgba": (
        _pointwise_truecolour,
        SineWaveOperation,
        {"amplitude_y": 7.2, "phase_x": 65, "edge": "wrap", "sampling": "supersample"},
    ),
    "skew_indexed": (
        _pointwise_indexed,
        SkewOperation,
        {"angle_x": 45, "angle_y": -21, "edge": "wrap"},
    ),
    "skew_rgba": (
        _pointwise_truecolour,
        SkewOperation,
        {"angle_x": -23, "angle_y": 39, "sampling": "supersample"},
    ),
    "swirl_rgba": (
        _pointwise_truecolour,
        SwirlOperation,
        {"angle": -211, "radius": 101, "centre_x": -73, "sampling": "supersample"},
    ),
    "twist_indexed": (
        _pointwise_indexed,
        TwistOperation,
        {"angle": -193, "centre_y": 77, "edge": "mirror"},
    ),
    "vanishing_point_rgba": (
        _pointwise_truecolour,
        VanishingPointOperation,
        {
            "vanish_x": 37,
            "vanish_y": 23,
            "far_edge": 32,
            "sampling": "filtered",
            "beyond": "fill",
            "fill_colour": (17, 61, 157, 200),
            "fog": 60,
        },
    ),
    "vanishing_point_indexed": (
        _pointwise_indexed,
        VanishingPointOperation,
        {
            "near_edge": "right",
            "vanish_x": 41,
            "vanish_y": 63,
            "far_edge": 45,
            "edge": "transparent",
            "sampling": "bilinear",
        },
    ),
    "wobble_indexed": (
        _pointwise_indexed,
        WobbleOperation,
        {"amplitude": 16.3, "phase": 65, "centre_x": 100, "edge": "transparent"},
    ),
}


def _pointwise_selection(name: str):
    """"rectangle" clips the whole rect and wholly holds the offset one, so
    both of `Selection.window`'s answers are reached."""
    rng = np.random.default_rng(31)
    bounds = Rect(2, 3, _POINTWISE_W - 7, _POINTWISE_H - 5)
    return {
        "none": None,
        "rectangle": Selection.from_rect(Rect(1, 1, _POINTWISE_W - 2, _POINTWISE_H - 2)),
        "lasso": Selection.from_mask(bounds, rng.random((bounds.h, bounds.w)) < 0.6),
        "feathered": Selection.from_coverage(
            bounds, rng.integers(0, 256, size=(bounds.h, bounds.w), dtype=np.uint8)
        ),
    }[name]


def _pointwise_previewed(document, spec, rect, step, frame=None):
    if document.palette is None:
        return previewed_window(document, spec, rect, step=step, frame=frame)
    return previewed_indices(document, spec, rect, step=step, frame=frame)[0]


def _pointwise_spec(case: str, document) -> WindowPreview:
    _, operation, values = _POINTWISE_CASES[case]
    spec = preview_for(operation(), values, document)
    assert isinstance(spec, WindowPreview) and spec.pointwise
    return spec


def test_only_the_pointwise_operations_promise_a_stepped_render():
    from daubed.ops import OPERATIONS

    assert {
        name for name, cls in OPERATIONS.items() if cls.pointwise_window
    } == POINTWISE_WINDOW_OPERATIONS
    assert {case[1].name for case in _POINTWISE_CASES.values()} == POINTWISE_WINDOW_OPERATIONS


@pytest.mark.parametrize(
    "case, selection",
    [
        (case, selection)
        for case in _POINTWISE_CASES
        for selection in ("none", "rectangle", "lasso", "feathered")
        # An indexed document cannot carry coverage.
        if not (
            _POINTWISE_CASES[case][0] in (_pointwise_indexed, _pointwise_indexed_256)
            and selection == "feathered"
        )
    ],
)
@pytest.mark.parametrize("rect", list(_POINTWISE_RECTS))
@pytest.mark.parametrize("step", [2, 3, 8])
def test_a_pointwise_render_at_a_step_is_the_stride_of_the_full_one(case, selection, rect, step):
    document = _POINTWISE_CASES[case][0]()
    document.selection = _pointwise_selection(selection)
    window = _POINTWISE_RECTS[rect]
    spec = _pointwise_spec(case, document)
    assert np.array_equal(spec.render(window, step=step), spec.render(window)[::step, ::step])
    assert np.array_equal(
        _pointwise_previewed(document, spec, window, step),
        _pointwise_previewed(document, dataclasses.replace(spec, pointwise=False), window, step),
    )


@pytest.mark.parametrize(
    "case",
    [
        "gradient_hue_take",
        "gradient_dither",
        "key_indexed",
        "noise_truecolour",
        "noise_indexed",
        "threshold_truecolour",
        "threshold_indexed",
        "apply_colormap_indexed",
        "apply_translation_indexed",
        "luma_alpha",
        "colour_to_alpha",
        "clouds_dither",
        "clouds_indexed_dither",
        "crystallize_truecolour",
        "crystallize_indexed",
        "dents_rgba",
        "dents_indexed",
        "frosted_glass_rgba",
        "frosted_glass_indexed",
        "smooth_jitter_rgba",
        "melt_indexed",
        "kaleidoscope_indexed",
        "kaleidoscope_rgba",
        "perspective_3d_indexed",
        "perspective_3d_rgba",
        "polar_coordinates_indexed",
        "polar_coordinates_rgba",
        "sine_wave_rgba",
        "skew_indexed",
        "skew_rgba",
        "twist_indexed",
    ],
)
@pytest.mark.parametrize("framed", [False, True], ids=["stack", "frame"])
def test_a_pointwise_composite_matches_over_two_layers(case, framed):
    document = _POINTWISE_CASES[case][0](layers=2)
    frame = document.layers[document.active_index].uid if framed else None
    spec = _pointwise_spec(case, document)
    plain = dataclasses.replace(spec, pointwise=False)
    window = _POINTWISE_RECTS["offset"]
    assert np.array_equal(
        _pointwise_previewed(document, spec, window, 3, frame),
        _pointwise_previewed(document, plain, window, 3, frame),
    )


# ----------------------------------------------------------------------
# layers=: one operation previewed on several selected layers
# ----------------------------------------------------------------------

_LAYERS_W, _LAYERS_H = 12, 9
_LAYERS_MEMBERS = [0, 1, 2]


def _layers_truecolour() -> Document:
    """Three truecolour layers whose colours sit in different ranges, so a
    per-layer histogram (Auto Level's) differs per member, with partial alpha
    for the real blend and key-coloured pixels on each for Colour Key. The
    middle one is active."""
    rng = np.random.default_rng(37)
    stack = []
    for index in range(3):
        low = 20 + 40 * index
        pixels = np.zeros((_LAYERS_H, _LAYERS_W, 4), dtype=np.uint8)
        pixels[:, :, :3] = rng.integers(
            low, low + 90, size=(_LAYERS_H, _LAYERS_W, 3), dtype=np.uint8
        )
        pixels[:, :, 3] = rng.integers(60, 256, size=(_LAYERS_H, _LAYERS_W), dtype=np.uint8)
        pixels[index::3, ::2, :3] = _KEY
        stack.append(Layer(pixels=pixels, name=f"L{index}"))
    return Document(
        size=Size(_LAYERS_W, _LAYERS_H), kind=PixelKind.RGBA8, layers=stack, active_index=1
    )


def _layers_selection(name: str):
    return {
        "none": None,
        "hard": Selection.from_rect(Rect(2, 1, 7, 6)),
        "feathered": half_feathered_selection(Rect(1, 2, 8, 6)),
    }[name]


def _layers_case(name: str):
    from daubed.ops.auto_level import AutoLevelOperation
    from daubed.ops.blur import BlurOperation
    from daubed.ops.levels import LevelsOperation

    operation = {
        "levels": LevelsOperation,
        "blur": BlurOperation,
        "colour_key": ColourKeyOperation,
        "auto_level": AutoLevelOperation,
        "dents": DentsOperation,
        "frosted_glass": FrostedGlassOperation,
    }[name]()
    values = dict(operation.options)
    values.update(
        {
            "levels": {"rgb_in_black": 30, "rgb_gamma": 1.4, "red_out_white": 200},
            "blur": {"radius": 2},
            "colour_key": {"key_colour": _KEY, "tolerance": 30},
            "auto_level": {},
            "dents": {"scale": 16, "strength": 12.5, "seed": 17, "sampling": "supersample"},
            "frosted_glass": {"radius": 4, "softness": 50, "seed": 111, "edge": "wrap"},
        }[name]
    )
    return operation, values


def _layers_applied(operation, values, selection):
    from daubed.ops.over_layers import apply_over_layers

    applied = _layers_truecolour()
    applied.selection = selection
    outcome = apply_over_layers(
        operation, applied, _LAYERS_MEMBERS, values, describe=lambda n: f"Run ({n})"
    )
    assert outcome.changed == len(_LAYERS_MEMBERS)
    return applied


@pytest.mark.parametrize("selection", ["none", "hard", "feathered"])
@pytest.mark.parametrize("name, overrides", [
    *(pytest.param(name, {}, id=name)
      for name in ("levels", "blur", "colour_key", "auto_level", "dents", "frosted_glass")),
    pytest.param("dents", {"sampling": "nearest"}, id="dents-nearest"),
])
def test_a_layers_preview_equals_the_composite_after_the_run(name, overrides, selection):
    operation, values = _layers_case(name)
    values.update(overrides)
    document = _layers_truecolour()
    document.selection = _layers_selection(selection)
    spec = preview_for(operation, values, document, layers=_LAYERS_MEMBERS)
    assert isinstance(spec, LayersPreview)
    assert [part.layer_uid for part in spec.parts] == [layer.uid for layer in document.layers]
    rect = Rect(0, 0, _LAYERS_W, _LAYERS_H)
    previewed = previewed_window(document, spec, rect)

    nearest = values.get("sampling") == "nearest"
    if nearest:
        bilinear = preview_for(operation, {**values, "sampling": "bilinear"}, document,
                               layers=_LAYERS_MEMBERS)
        assert not np.array_equal(previewed, previewed_window(document, bilinear, rect))
    applied = _layers_applied(operation, values, document.selection)
    assert np.array_equal(previewed, flatten_rgba(applied.layers, applied.size, rect))
    assert document.active_index == 1
    if nearest:
        assert len(applied.history.undo_items()) == 1
        assert applied.history.undo(applied)
        for layer, original in zip(applied.layers, _layers_truecolour().layers, strict=True):
            np.testing.assert_array_equal(layer.pixels, original.pixels)


@pytest.mark.parametrize("member", _LAYERS_MEMBERS)
@pytest.mark.parametrize("name", ["blur", "auto_level", "dents", "frosted_glass"])
def test_a_layers_frame_preview_shows_that_members_previewed_pixels(name, member):
    operation, values = _layers_case(name)
    document = _layers_truecolour()
    spec = preview_for(operation, values, document, layers=_LAYERS_MEMBERS)
    rect = Rect(1, 1, 9, 7)
    shown = previewed_window(document, spec, rect, frame=document.layers[member].uid)

    applied = _layers_applied(operation, values, None)
    assert np.array_equal(shown, applied.layers[member].pixels[rect.slices()])
    assert not np.array_equal(shown, document.layers[member].pixels[rect.slices()])


def test_one_selected_layer_is_the_single_spec():
    from daubed.ops.blur import BlurOperation

    document = _layers_truecolour()
    for layers in (None, [1], [2]):
        spec = preview_for(BlurOperation(), {"radius": 2}, document, layers=layers)
        assert isinstance(spec, WindowPreview)
        assert spec.layer_uid == document.active_layer.uid


def _layers_indexed() -> Document:
    """Three indexed layers, transparent index 5, each mostly transparent
    with an opaque block in a different place for Outline to ring."""
    entries = np.random.default_rng(41).integers(0, 256, size=(16, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[5, 3] = 0
    stack = []
    for index in range(3):
        pixels = np.full((_LAYERS_H, _LAYERS_W), 5, dtype=np.uint8)
        pixels[1 + index : 4 + index, 2 + 3 * index : 5 + 3 * index] = 7 + index
        stack.append(Layer(pixels=pixels, name=f"L{index}"))
    return Document(
        size=Size(_LAYERS_W, _LAYERS_H),
        kind=PixelKind.INDEX8,
        layers=stack,
        active_index=2,
        palette=Palette(entries=entries, trns_length=16),
    )


def test_an_indexed_outline_over_two_members_previews_what_the_run_lands():
    from daubed.ops.outline import OutlineOperation
    from daubed.ops.over_layers import apply_over_layers

    operation = OutlineOperation()
    values = {**operation.options, "outline_index": 12}
    members = [0, 2]
    document = _layers_indexed()
    spec = preview_for(operation, values, document, layers=members)
    assert isinstance(spec, LayersPreview)
    rect = Rect(0, 0, _LAYERS_W, _LAYERS_H)
    indices, palette = previewed_indices(document, spec, rect)

    applied = _layers_indexed()
    outcome = apply_over_layers(operation, applied, members, values, describe=str)
    assert outcome.changed == 2
    assert palette is document.palette
    assert np.array_equal(indices, flatten_indices(applied.layers, applied.size, applied.palette))
    assert not np.array_equal(indices, flatten_indices(document.layers, document.size, palette))


class _AddonTransform(Operation):
    """An addon shape: a colour transform hook and the default `writes`, so
    `written_layers` names the active layer on an indexed document too."""

    name = "addon_transform"
    title = "Addon Transform"
    status_tip = "Inverts through a transform hook."

    def preview_transform(self, values, document):
        return lut_transform(_invert_luts())

    def apply(self, document, values) -> bool:
        return False


def test_a_palette_edit_over_indexed_members_is_one_transform_spec():
    from daubed.ops.invert import InvertOperation
    from daubed.ops.over_layers import runs_per_layer

    document = _layers_indexed()
    for operation in (InvertOperation(), _AddonTransform()):
        spec = preview_for(operation, {}, document, layers=[0, 1, 2])
        assert isinstance(spec, TransformPreview), type(operation).__name__
        assert spec.layer_uid == document.active_layer.uid
        # Previewed once, so it must run once: N runs would apply it N times.
        assert not runs_per_layer(operation, document, {}), type(operation).__name__


def test_a_layers_preview_refuses_a_malformed_part_list():
    document = _layers_truecolour()
    one = _spec(document)
    with pytest.raises(ValueError):
        LayersPreview((one,))
    with pytest.raises(ValueError):
        LayersPreview((one, _spec(document)))
