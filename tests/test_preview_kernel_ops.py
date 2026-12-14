"""Every kernel operation's preview equals its commit.

Each op builds its seam arguments once, in `_kernel`, and hands them to
`apply_kernel` to commit or to `kernel_preview` to preview. The oracle here
is the one `tests/test_preview_pointwise_ops.py` runs for the pointwise ops:
build the spec through `preview_for`, render it over a rect, apply the op to
a fresh copy, flatten that over the same rect, and require the two to be
identical. Both documents have two layers, and the indexed one's palette
puts the transparent index at 4, not 0.

Controls, each verified red and then restored:

- `kernel_window`'s halo shrunk to `radius - 1`: sub-rect cases of every op
  with a nonzero radius turn red (whole-document ones stay green), since a
  preview window then reads clamp-repeated pixels where the commit reads real
  neighbours. The indexed shadow needed its crisp case to show it.
- Blur's `preview_window` rendering without the selection (a copy of the
  document with `selection` cleared handed to `kernel_preview`): Blur's cases
  that meet a selection turn red, and no other op's.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from ops_fixtures import adversarial_palette

from daubed.core.document import Document
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import WindowPreview, preview_for, previewed_indices, previewed_window
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.ops.antialias import AntialiasOperation
from daubed.ops.apply_colormap import ApplyColormapOperation
from daubed.ops.apply_translation import ApplyTranslationOperation
from daubed.ops.bleed_edges import BleedEdgesOperation
from daubed.ops.blur import BlurOperation
from daubed.ops.box_blur import BoxBlurOperation
from daubed.ops.clouds import CloudsOperation
from daubed.ops.despeckle import DespeckleOperation
from daubed.ops.drop_shadow import DropShadowOperation
from daubed.ops.edge_detection import EdgeDetectionOperation
from daubed.ops.emboss import EmbossOperation
from daubed.ops.feather import FeatherOperation
from daubed.ops.glow import GlowOperation
from daubed.ops.median import MedianOperation
from daubed.ops.morphology import MorphologyOperation
from daubed.ops.noise import AddNoiseOperation
from daubed.ops.normal_map import NormalMapOperation
from daubed.ops.oil_paint import OilPaintOperation
from daubed.ops.pastel import PastelOperation
from daubed.ops.reduce_noise import ReduceNoiseOperation
from daubed.ops.relight import RelightOperation
from daubed.ops.scatter import ScatterColoursOperation
from daubed.ops.sharpen import SharpenOperation
from daubed.ops.surface_blur import SurfaceBlurOperation
from daubed.ops.threshold import ThresholdOperation
from daubed.render.compositor import document_fingerprint

W, H = 24, 18
TRANSPARENT = 4


def _sprite_mask() -> tuple[np.ndarray, np.ndarray]:
    """`(solid, rim)`: an off-centre ellipse with a partial rim and a hole,
    so dilate, erode, feather, bleed and shadow all have an edge to work on."""
    ys, xs = np.mgrid[0:H, 0:W]
    distance = ((xs - 11.5) / 8.0) ** 2 + ((ys - 8.5) / 6.0) ** 2
    solid = distance < 0.6
    solid[8, 9:11] = False
    rim = (distance >= 0.6) & (distance < 1.0)
    return solid, rim


def _truecolour() -> Document:
    rng = np.random.default_rng(41)
    bottom = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
    top = np.zeros((H, W, 4), dtype=np.uint8)
    # Colour everywhere, including under alpha 0, so a straight-alpha leak shows.
    top[:, :, :3] = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    solid, rim = _sprite_mask()
    top[solid, 3] = 255
    top[rim, 3] = 128
    return Document(
        size=Size(W, H),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")],
        active_index=1,
    )


def _blocky_truecolour() -> Document:
    """Opaque 8x8 blocks with small steps and grain, grid at phase (3, 5), so
    Reduce Noise's deblocking path (a wider halo) is the one exercised."""
    from daubed.ops.reduce_noise import grid_phase

    document = _truecolour()
    rng = np.random.default_rng(53)
    by, bx = (np.arange(H) - 5) // 8 + 1, (np.arange(W) - 3) // 8 + 1
    levels = 100 + 10 * rng.integers(-1, 2, (by.max() + 1, bx.max() + 1))
    top = np.empty((H, W, 4), dtype=np.uint8)
    top[:, :, :3] = (levels[by[:, None], bx[None, :]][:, :, None] + rng.integers(-2, 3, (H, W, 3)))
    top[:, :, 3] = 255
    assert grid_phase(top) == (3, 5)
    document.layers[1].pixels[...] = top
    return document


def _tiling_truecolour() -> Document:
    """Opaque few-level content right up to every canvas edge, on top of
    `_truecolour`'s random bottom layer, so a wrapped read pulls in real
    pixels from the opposite edge rather than premultiplied zeros."""
    document = _truecolour()
    rng = np.random.default_rng(47)
    top = (rng.integers(0, 3, size=(H, W, 4)) * 120).astype(np.uint8)
    top[:, :, 3] = 255
    document.layers[1].pixels[...] = top
    return document


def _indexed() -> Document:
    rng = np.random.default_rng(43)
    opaque = np.array([0, 1, 2, 3, 5, 6, 7], dtype=np.uint8)
    bottom = rng.integers(0, 8, size=(H, W), dtype=np.uint8)
    top = np.full((H, W), TRANSPARENT, dtype=np.uint8)
    solid, rim = _sprite_mask()
    body = solid | rim
    top[body] = rng.choice(opaque, size=int(body.sum()))
    palette = adversarial_palette()
    assert palette.transparent_index == TRANSPARENT
    return Document(
        size=Size(W, H),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")],
        palette=palette,
        active_index=1,
    )


def _stripe_selection() -> Selection:
    bounds = Rect(5, 4, 13, 10)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[::3, :] = True
    mask[:, 1::4] = True
    return Selection.from_mask(bounds, mask)


def _speckled(make):
    doc = make()
    top = doc.active_layer.pixels
    if doc.palette is None:
        top[:] = (32, 103, 122, 255)
        fleck = (240, 15, 67, 255)
    else:
        top[:] = 0
        fleck = 5
    top[7, 8] = top[10, 15] = top[12, 20] = fleck
    return doc


SELECTIONS = {
    "none": lambda: None,
    "rect": lambda: Selection.from_rect(Rect(4, 3, 12, 9)),
    "mask": _stripe_selection,
}

RECTS = {
    "whole": Rect(0, 0, W, H),
    "interior": Rect(7, 5, 6, 4),
    "left_edge": Rect(0, 6, 5, 5),
    "top_edge": Rect(8, 0, 5, 4),
    "right_edge": Rect(W - 5, 7, 5, 5),
    "bottom_edge": Rect(9, H - 4, 6, 4),
    "one_by_one": Rect(11, 8, 1, 1),
    "straddles_selection": Rect(2, 2, 6, 5),
    "outside_selection": Rect(19, 15, 5, 3),
}

_SHADOW = {"distance": 3, "angle": 30, "shadow_radius": 2, "opacity": 80}
_CLOUDS_INDEXED = {"scale": 8, "seed": 2, "index_a": 0, "index_b": 7}

#: `(id, operation factory, values)`, each chosen to change the fixture.
TRUECOLOUR_CASES = [
    ("blur", BlurOperation, {"radius": 3}),
    ("box_blur", BoxBlurOperation, {"radius": 3}),
    ("median", MedianOperation, {"radius": 3, "percentile": 69}),
    ("despeckle", DespeckleOperation, {"max_area": 4}),
    ("surface_blur", SurfaceBlurOperation, {"radius": 3, "threshold": 255}),
    ("reduce_noise", ReduceNoiseOperation, {"radius": 2, "strength": 100, "colour_noise": 100}),
    ("reduce_noise_jpeg", ReduceNoiseOperation, {"radius": 1, "strength": 30, "jpeg": True}),
    ("oil_paint", OilPaintOperation, {"radius": 3, "strength": 83}),
    ("pastel", PastelOperation, {"radius": 4, "strength": 87, "grain": 100, "seed": 29}),
    ("sharpen", SharpenOperation, {"radius": 2, "amount": 150, "sharpen_alpha": True}),
    ("glow", GlowOperation, {"radius": 3, "brightness": 40, "contrast": 30, "spread": True}),
    ("feather", FeatherOperation, {"radius": 2}),
    ("dilate", MorphologyOperation, {"mode": "dilate", "width": 5, "height": 3}),
    ("erode", MorphologyOperation, {"mode": "erode", "width": 3, "height": 5}),
    ("drop_shadow", DropShadowOperation, {**_SHADOW, "shadow_colour": (200, 20, 40, 255)}),
    ("drop_shadow_only", DropShadowOperation, {**_SHADOW, "only_draw_shadow": True}),
    ("antialias", AntialiasOperation, {"strength": 100}),
    (
        "antialias_outline_tolerance",
        AntialiasOperation,
        {"strength": 100, "edges": "outline", "tolerance": 10},
    ),
    ("antialias_wrap", AntialiasOperation, {"strength": 100, "wrap": True}),
    # Reach 4, so a preview halo that disagrees with the commit's shows.
    ("antialias_along_edges", AntialiasOperation, {"method": "along_edges", "reach": 4}),
    ("bleed_edges", BleedEdgesOperation, {"distance": 3}),
    ("noise", AddNoiseOperation, {"intensity": 40, "saturation": 50, "coverage": 70, "seed": 5}),
    ("clouds", CloudsOperation, {"scale": 8, "roughness": 60, "seed": 2}),
    (
        "clouds_simplex",
        CloudsOperation,
        {"scale": 8, "seed": 2, "basis": "simplex", "fractal": "ridged", "tileable": True},
    ),
    ("scatter", ScatterColoursOperation, {"density": 60, "seed": 5, "onto_transparent": True}),
    ("threshold", ThresholdOperation, {"source": "red", "cutoff": 100}),
    # A non-default angle, so the bilinear stencil reaches along both axes.
    ("emboss_grey", EmbossOperation, {"height": 3, "angle": 30}),
    ("emboss_shade", EmbossOperation, {"height": 2, "source": "silhouette", "style": "shade"}),
    ("normal_map", NormalMapOperation, {"smoothing": 2, "depth": 11, "source": "red"}),
    ("relight", RelightOperation, {"old_angle": 200, "new_angle": 30, "width": 4, "strength": 150}),
    ("edge_thin", EdgeDetectionOperation, {"operator": "thin", "source": "rgb", "grow": 2}),
]

INDEXED_CASES = [
    ("median", MedianOperation, {"radius": 2}),
    ("despeckle", DespeckleOperation, {"max_area": 4}),
    ("dilate", MorphologyOperation, {"mode": "dilate", "width": 5, "height": 3}),
    ("erode", MorphologyOperation, {"mode": "erode", "width": 3, "height": 5}),
    ("drop_shadow", DropShadowOperation, {**_SHADOW, "shadow_index": 2}),
    ("drop_shadow_only", DropShadowOperation, {**_SHADOW, "only_draw_shadow": True}),
    # Crisp, so a halo one pixel short shows on this fixture rather than
    # rounding away under the dither.
    (
        "drop_shadow_crisp",
        DropShadowOperation,
        {"distance": 3, "angle": 45, "shadow_radius": 0, "opacity": 100, "shadow_index": 2},
    ),
    (
        "noise",
        AddNoiseOperation,
        {"intensity": 40, "coverage": 70, "seed": 5, "index_a": 1, "index_b": 6},
    ),
    (
        "scatter",
        ScatterColoursOperation,
        {
            "density": 60,
            "seed": 5,
            "pool": {"indices": ((1, 1), (6, 2)), "colours": (((1, 2, 3), 1),)},
        },
    ),
    ("threshold", ThresholdOperation, {"source": "alpha", "cutoff": 100}),
    # Over `_indexed_full`: partial entries 1 to 3 land on opaque targets and
    # keep their index, since no other entry shares their alpha.
    ("apply_colormap", ApplyColormapOperation, {"row": 26, "fade": (200, 0, 0, 255)}),
    # Over the 8-entry palette as it is: the reversal sends partial entries
    # onto opaque ones and back, which the landing guard resolves.
    ("apply_translation", ApplyTranslationOperation, {"translation": "0:7=7:0"}),
    ("clouds_ramp", CloudsOperation, {**_CLOUDS_INDEXED}),
    ("clouds_dither", CloudsOperation, {**_CLOUDS_INDEXED, "render": "dither"}),
    ("clouds_cells", CloudsOperation, {**_CLOUDS_INDEXED, "basis": "cells", "tileable": True}),
    ("antialias", AntialiasOperation, {"strength": 100}),
    ("antialias_along_edges", AntialiasOperation, {"method": "along_edges", "reach": 4}),
    ("edge_thin", EdgeDetectionOperation, {"operator": "thin", "source": "rgb", "grow": 1,
                                          "edge_index": 6}),
]


#: Truecolour cases that need their own fixture, by id; the rest use
#: `_truecolour`. Wrap changes nothing on a sprite inside a transparent
#: margin, which premultiplies to zero at every edge.
TRUECOLOUR_FIXTURES = {
    "antialias_wrap": _tiling_truecolour,
    "despeckle": lambda: _speckled(_truecolour),
    "reduce_noise_jpeg": lambda: _blocky_truecolour(),
}


def _truecolour_for(case):
    return TRUECOLOUR_FIXTURES.get(case[0], _truecolour)


def _indexed_full() -> Document:
    """`_indexed` with its palette padded to 256 opaque greys, for an operation
    needing a full palette. The partial and transparent entries stay put."""
    document = _indexed()
    entries = np.full((256, 4), 255, dtype=np.uint8)
    entries[:, :3] = np.arange(256, dtype=np.uint8)[:, None]
    entries[: len(document.palette)] = document.palette.entries
    document.palette = Palette(entries=entries)
    return document


def _indexed_for(case):
    if case[0] == "apply_colormap":
        return _indexed_full
    return (lambda: _speckled(_indexed)) if case[0] == "despeckle" else _indexed


def _ids(cases):
    return [case[0] for case in cases]


def _render(document: Document, spec, rect: Rect) -> np.ndarray:
    if document.palette is None:
        return previewed_window(document, spec, rect)
    indices, palette = previewed_indices(document, spec, rect)
    assert palette is document.palette
    return indices


def _flatten(document: Document, rect: Rect) -> np.ndarray:
    if document.palette is None:
        return flatten_rgba(document.layers, document.size, rect)
    return flatten_indices(document.layers, document.size, document.palette, rect)


def _previewed(make, factory, values, selection_name, rect):
    document = make()
    document.selection = SELECTIONS[selection_name]()
    spec = preview_for(factory(), values, document)
    assert isinstance(spec, WindowPreview)
    return _render(document, spec, rect)


@pytest.mark.parametrize("factory, values", [
    (OilPaintOperation, {"radius": 3, "strength": 77}),
    (PastelOperation, {"radius": 4, "grain": 100, "seed": 29}),
])
def test_artistic_stepped_canvas_composites_full_resolution_candidates(qapp, factory, values):
    from daubed.render.buffers import pack_premultiplied
    from daubed.render.compositor import DocumentCompositor
    from daubed.ui.canvas_widget import CanvasItem

    doc = _truecolour()
    rect = Rect(2, 1, W - 2, H - 1)
    coverage = (np.arange(rect.w * rect.h).reshape(rect.h, rect.w) * 23 % 256).astype(np.uint8)
    doc.selection = Selection.from_coverage(rect, coverage)
    committed = copy.deepcopy(doc)
    spec = preview_for(factory(), values, doc)
    assert isinstance(spec, WindowPreview) and not spec.pointwise
    item = CanvasItem(DocumentCompositor(doc))
    packed, full = item._preview_build(spec, rect, 3)()
    assert full is not None

    assert factory().apply(committed, values, NULL_PROGRESS)
    applied = flatten_rgba(committed.layers, committed.size, rect)
    original = flatten_rgba(doc.layers, doc.size, rect)
    assert np.any(applied[::3, ::3] != original[::3, ::3])
    np.testing.assert_array_equal(packed, pack_premultiplied(applied[::3, ::3]))


@pytest.mark.parametrize("factory", [OilPaintOperation, PastelOperation])
def test_artistic_selected_layers_group_undo_and_preserve_the_other_layer(factory):
    from daubed.ops.over_layers import apply_over_layers

    doc = _truecolour()
    doc.layers.append(Layer(pixels=np.roll(doc.layers[0].pixels, 11, axis=1), name="L2"))
    original = [layer.pixels.copy() for layer in doc.layers]
    doc.selection = _stripe_selection()
    selection = doc.selection
    result = apply_over_layers(factory(), doc, [0, 2], {}, describe=lambda n: f"Art ({n})")
    assert result.changed == 2 and doc.selection is selection and doc.active_index == 1
    assert [item.description for item in doc.history.undo_items()] == ["Art (2)"]
    applied = [layer.pixels.copy() for layer in doc.layers]
    assert all(np.any(applied[i] != original[i]) for i in (0, 2))
    np.testing.assert_array_equal(applied[1], original[1])
    assert doc.history.undo(doc)
    for layer, expected in zip(doc.layers, original):
        np.testing.assert_array_equal(layer.pixels, expected)
    assert doc.history.redo(doc)
    for layer, expected in zip(doc.layers, applied):
        np.testing.assert_array_equal(layer.pixels, expected)


def _committed(make, factory, values, selection_name, rect):
    applied = make()
    applied.selection = SELECTIONS[selection_name]()
    # A case whose commit changes nothing would make the equality vacuous.
    assert _apply(factory(), applied, values)
    return _flatten(applied, rect)


def _apply(operation, document, values):
    return (
        operation.apply(document, values, NULL_PROGRESS)
        if operation.long_running
        else operation.apply(document, values)
    )


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
@pytest.mark.parametrize("case", TRUECOLOUR_CASES, ids=_ids(TRUECOLOUR_CASES))
def test_a_truecolour_kernel_preview_equals_the_commit(case, selection_name, rect_name):
    _, factory, values = case
    rect = RECTS[rect_name]
    make = _truecolour_for(case)
    np.testing.assert_array_equal(
        _previewed(make, factory, values, selection_name, rect),
        _committed(make, factory, values, selection_name, rect),
    )


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
@pytest.mark.parametrize("case", INDEXED_CASES, ids=_ids(INDEXED_CASES))
def test_an_indexed_kernel_preview_equals_the_commit(case, selection_name, rect_name):
    _, factory, values = case
    rect = RECTS[rect_name]
    make = _indexed_for(case)
    np.testing.assert_array_equal(
        _previewed(make, factory, values, selection_name, rect),
        _committed(make, factory, values, selection_name, rect),
    )


_ALL_CASES = [("truecolour", _truecolour_for(case), case) for case in TRUECOLOUR_CASES] + [
    ("indexed", _indexed_for(case), case) for case in INDEXED_CASES
]
_ALL_IDS = [f"{kind}-{case[0]}" for kind, _, case in _ALL_CASES]


def _rendered_layer(make, factory, values, selection_name, rect):
    document = make()
    document.selection = SELECTIONS[selection_name]()
    return preview_for(factory(), values, document).render(rect)


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_kernel_render_equals_the_committed_layer(kind, make, case, selection_name, rect_name):
    """The layer itself, not only the composite: Bleed Edges rewrites colour
    under alpha 0, which no composite can show."""
    _, factory, values = case
    rect = RECTS[rect_name]
    applied = make()
    applied.selection = SELECTIONS[selection_name]()
    assert _apply(factory(), applied, values)
    np.testing.assert_array_equal(
        _rendered_layer(make, factory, values, selection_name, rect),
        applied.layers[applied.active_index].pixels[rect.slices()],
    )


@pytest.mark.parametrize("rect_name", ["whole", "straddles_selection", "interior"])
@pytest.mark.parametrize("case", TRUECOLOUR_CASES, ids=_ids(TRUECOLOUR_CASES))
def test_a_feathered_selection_renders_what_the_commit_lands(case, rect_name):
    """The soft edge has no hard seam in the preview either: a coverage
    selection's render is the committed layer, band pixels included."""
    from ops_fixtures import half_feathered_selection

    _, factory, values = case
    rect = RECTS[rect_name]
    make = _truecolour_for(case)
    selection = half_feathered_selection(Rect(4, 3, 12, 9))
    document = make()
    document.selection = selection
    applied = make()
    applied.selection = selection
    assert _apply(factory(), applied, values)
    rendered = preview_for(factory(), values, document).render(rect)
    np.testing.assert_array_equal(
        rendered, applied.layers[applied.active_index].pixels[rect.slices()]
    )
    unfeathered = make()
    unfeathered.selection = Selection.from_rect(Rect(4, 3, 12, 9))
    assert not np.array_equal(
        preview_for(factory(), values, unfeathered).render(RECTS["whole"]),
        preview_for(factory(), values, document).render(RECTS["whole"]),
    )


@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_selection_changes_what_the_kernel_preview_renders(kind, make, case):
    """So the selection cases above cannot pass by the selection doing nothing."""
    _, factory, values = case
    whole = RECTS["whole"]
    for name in ("rect", "mask"):
        assert not np.array_equal(
            _rendered_layer(make, factory, values, name, whole),
            _rendered_layer(make, factory, values, "none", whole),
        )


@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_kernel_preview_touches_nothing(kind, make, case):
    _, factory, values = case
    document = make()
    document.selection = _stripe_selection()
    before_fingerprint = document_fingerprint(document)
    before_pixels = [layer.pixels.copy() for layer in document.layers]
    before_revisions = [layer.revision for layer in document.layers]
    before_undo = len(document.history.undo_items())

    spec = preview_for(factory(), values, document)
    rendered = spec.render(RECTS["interior"])
    _render(document, spec, RECTS["whole"])

    assert not np.shares_memory(rendered, document.layers[document.active_index].pixels)
    assert document_fingerprint(document) == before_fingerprint
    for layer, pixels in zip(document.layers, before_pixels):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert [layer.revision for layer in document.layers] == before_revisions
    assert len(document.history.undo_items()) == before_undo


TRUECOLOUR_ONLY = [
    BlurOperation,
    SharpenOperation,
    GlowOperation,
    FeatherOperation,
    BleedEdgesOperation,
    NormalMapOperation,
    RelightOperation,
]


@pytest.mark.parametrize("factory", TRUECOLOUR_ONLY, ids=lambda f: f.name)
def test_a_truecolour_only_kernel_op_previews_nothing_on_an_indexed_document(factory):
    """The same refusal `apply` makes, so the builder never runs a colour
    kernel over an index channel."""
    document = _indexed()
    before = document.layers[1].pixels.copy()
    assert preview_for(factory(), {}, document) is None
    assert _apply(factory(), document, {}) is False
    np.testing.assert_array_equal(document.layers[1].pixels, before)


def test_indexed_erode_with_no_transparent_index_previews_nothing():
    """Erode has nowhere to write "not there", so `apply` records nothing and
    the preview agrees by showing the plain composite."""
    document = _indexed()
    entries = document.palette.entries.copy()
    entries[:, 3] = 255
    document.palette = Palette(entries=entries, trns_length=0)
    assert document.palette.transparent_index is None
    values = {"mode": "erode", "width": 3, "height": 3}
    assert preview_for(MorphologyOperation(), values, document) is None
    assert MorphologyOperation().apply(copy.deepcopy(document), values) is False


def _reach(alpha: np.ndarray, distance: int) -> np.ndarray:
    """Transparent cells within Chebyshev `distance` of a non-transparent one,
    by shifted maxima of the opaque mask, clipped to the canvas."""
    opaque = alpha != 0
    h, w = opaque.shape
    near = np.zeros_like(opaque)
    for dy in range(-distance, distance + 1):
        for dx in range(-distance, distance + 1):
            shifted = np.zeros_like(opaque)
            shifted[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = opaque[
                max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)
            ]
            near |= shifted
    return near & ~opaque


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
def test_the_bleed_reveal_is_the_commit_with_the_reach_made_opaque(selection_name, rect_name):
    """The one deliberate exception to preview == commit, pinned to exactly
    the band the bleed wrote, inside the selection."""
    from daubed.ops.base import PREVIEW_REVEAL

    distance = 3
    rect = RECTS[rect_name]
    applied = _truecolour()
    applied.selection = SELECTIONS[selection_name]()
    before_alpha = applied.active_layer.pixels[:, :, 3].copy()
    assert _apply(BleedEdgesOperation(), applied, {"distance": distance})
    expected = applied.active_layer.pixels.copy()
    band = _reach(before_alpha, distance)
    if applied.selection is not None:
        band &= applied.selection.to_mask(applied.size)
    assert band.any()
    expected[band, 3] = 255

    rendered = _rendered_layer(
        _truecolour, BleedEdgesOperation, {"distance": distance, PREVIEW_REVEAL: True},
        selection_name, rect,
    )
    np.testing.assert_array_equal(rendered, expected[rect.slices()])
