"""Outline, Pixelate and Make Seamless: each preview equals its commit.

These three write through their own code rather than one of the shared
builders, so each has a `render(rect)` that its `apply` also calls over the
write rect. Outline is Morphology's shape (a dilate read through `CLAMP` with
a validity mask), so it runs on `kernel_window` like the kernel ops. Pixelate
gathers each block's document-anchored top-left, and Make Seamless reads the
half-offset copy, the weight, the dither phase and the cut by absolute
position, so any rect answers with the matching crop of the whole.

The fixtures, rects and selections are the kernel ops' own, and so is the
oracle: render through `preview_for` over a rect, apply to a fresh copy,
flatten that over the same rect, require the two identical, and compare the
rendered layer against the committed one directly as well.

Controls, each verified red and then restored:

- `kernel_window`'s halo shrunk to `radius - 1`: 8 Outline cases turn red
  (the straddling and outside rects with no selection, on both kinds and in
  both comparisons), where a ring pixel's nearest opaque neighbour sits just
  past the rect. Pixelate and Seamless stay green: neither reads through
  that seam.
- Each op's `preview_window` rendering without the selection (a shallow copy
  of the document with `selection` cleared handed to its builder, while
  `apply` keeps the real one): that op's rect and mask cases turn red, and
  no other op's.
- Pixelate's block grid, or Seamless's dither phase, anchored to the rendered
  rect instead of the document: that op's cases turn red.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.preview import WindowPreview, preview_for
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.outline import OutlineOperation
from daubed.ops.pixelate import PixelateOperation
from daubed.ops.seamless import SeamlessOperation
from daubed.render.compositor import document_fingerprint
from tests.test_preview_kernel_ops import (
    RECTS,
    SELECTIONS,
    _committed,
    _indexed,
    _previewed,
    _render,
    _rendered_layer,
    _stripe_selection,
    _truecolour,
)

#: `(id, operation factory, values)`, each chosen to change the fixture under
#: every selection. Band 8 is the fixture's `max_band`, so the band reaches
#: both the rectangular and the striped selection.
TRUECOLOUR_CASES = [
    ("outline", OutlineOperation, {"thickness": 1, "outline_colour": (10, 200, 30, 255)}),
    ("outline_thick", OutlineOperation, {"thickness": 3, "outline_colour": (250, 0, 90, 200)}),
    (
        "outline_inside_cut",
        OutlineOperation,
        {"position": "inside", "corners": "cut", "thickness": 2, "outline_colour": (9, 9, 9, 255)},
    ),
    (
        "outline_luma_above",
        OutlineOperation,
        {"shape": "luma_above", "threshold": 128, "outline_colour": (200, 10, 10, 255)},
    ),
    ("outline_darkened", OutlineOperation, {"colour_mode": "darkened", "thickness": 2}),
    ("pixelate", PixelateOperation, {"cell_size": 3}),
    ("pixelate_wide", PixelateOperation, {"cell_size": 5}),
    ("pixelate_average", PixelateOperation, {"cell_size": 3, "downsample": "average"}),
    ("seamless_cut", SeamlessOperation, {"band": 8, "blend": "cut", "axis": "both"}),
    ("seamless_cut_across", SeamlessOperation, {"band": 8, "blend": "cut", "axis": "horizontal"}),
    ("seamless_cut_down", SeamlessOperation, {"band": 8, "blend": "cut", "axis": "vertical"}),
    (
        "seamless_cut_best",
        SeamlessOperation,
        {"band": 8, "blend": "cut", "axis": "both", "source": "best"},
    ),
    ("seamless_dither", SeamlessOperation, {"band": 8, "blend": "dither", "axis": "both"}),
    ("seamless_smooth", SeamlessOperation, {"band": 8, "blend": "smooth", "axis": "both"}),
    ("seamless_across", SeamlessOperation, {"band": 8, "blend": "dither", "axis": "horizontal"}),
    ("seamless_down", SeamlessOperation, {"band": 8, "blend": "smooth", "axis": "vertical"}),
    (
        "gradient_map_gradient_alpha",
        GradientMapOperation,
        {
            "alpha": "gradient",
            "channel": "hue",
            "offset": -40,
            "gradient": ((0, (255, 0, 0, 0)), (100.5, (0, 200, 40, 128)), (255, (0, 0, 255))),
        },
    ),
    (
        "gradient_map_by_alpha",
        GradientMapOperation,
        {"channel": "alpha", "gradient": ((0, (20, 0, 60)), (255, (255, 230, 90)))},
    ),
    (
        "gradient_map_dithered",
        GradientMapOperation,
        {
            "steps": "dither",
            "step_count": 4,
            "mix": 70,
            "gradient": ((0, (20, 0, 60)), (128, (200, 40, 10)), (255, (255, 230, 90))),
        },
    ),
    (
        "gradient_map_multiply",
        GradientMapOperation,
        {
            "alpha": "multiply",
            "channel": "value",
            "repeat": 2,
            "gradient": ((0, (255, 0, 0, 0)), (100.5, (0, 200, 40, 128)), (255, (0, 0, 255))),
        },
    ),
]

INDEXED_CASES = [
    ("outline", OutlineOperation, {"thickness": 1, "outline_index": 6}),
    ("outline_thick", OutlineOperation, {"thickness": 3, "outline_index": 2}),
    (
        "outline_inside_cut",
        OutlineOperation,
        {"position": "inside", "corners": "cut", "thickness": 2, "outline_index": 6},
    ),
    (
        "outline_luma_above",
        OutlineOperation,
        {"shape": "luma_above", "threshold": 128, "outline_index": 0},
    ),
    ("outline_darkened", OutlineOperation, {"colour_mode": "darkened", "thickness": 2}),
    ("pixelate", PixelateOperation, {"cell_size": 3}),
    ("pixelate_wide", PixelateOperation, {"cell_size": 5}),
    ("seamless_cut", SeamlessOperation, {"band": 8, "blend": "cut", "axis": "both"}),
    ("seamless_cut_across", SeamlessOperation, {"band": 8, "blend": "cut", "axis": "horizontal"}),
    ("seamless_cut_down", SeamlessOperation, {"band": 8, "blend": "cut", "axis": "vertical"}),
    (
        "seamless_cut_best",
        SeamlessOperation,
        {"band": 8, "blend": "cut", "axis": "both", "source": "best"},
    ),
    ("seamless_dither", SeamlessOperation, {"band": 8, "blend": "dither", "axis": "both"}),
    # Smooth is stored but runs as the default blend on an indexed document.
    ("seamless_smooth_stored", SeamlessOperation, {"band": 8, "blend": "smooth"}),
    ("seamless_across", SeamlessOperation, {"band": 8, "blend": "dither", "axis": "horizontal"}),
    ("seamless_down", SeamlessOperation, {"band": 8, "blend": "dither", "axis": "vertical"}),
]


def _ids(cases):
    return [case[0] for case in cases]


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
@pytest.mark.parametrize("case", TRUECOLOUR_CASES, ids=_ids(TRUECOLOUR_CASES))
def test_a_truecolour_hand_rolled_preview_equals_the_commit(case, selection_name, rect_name):
    _, factory, values = case
    rect = RECTS[rect_name]
    np.testing.assert_array_equal(
        _previewed(_truecolour, factory, values, selection_name, rect),
        _committed(_truecolour, factory, values, selection_name, rect),
    )


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
@pytest.mark.parametrize("case", INDEXED_CASES, ids=_ids(INDEXED_CASES))
def test_an_indexed_hand_rolled_preview_equals_the_commit(case, selection_name, rect_name):
    _, factory, values = case
    rect = RECTS[rect_name]
    np.testing.assert_array_equal(
        _previewed(_indexed, factory, values, selection_name, rect),
        _committed(_indexed, factory, values, selection_name, rect),
    )


_ALL_CASES = [("truecolour", _truecolour, case) for case in TRUECOLOUR_CASES] + [
    ("indexed", _indexed, case) for case in INDEXED_CASES
]
_ALL_IDS = [f"{kind}-{case[0]}" for kind, _, case in _ALL_CASES]


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", list(SELECTIONS))
@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_hand_rolled_render_equals_the_committed_layer(
    kind, make, case, selection_name, rect_name
):
    """The layer itself, not only the composite: Outline and a smooth
    Seamless both write colour a composite can hide under low alpha."""
    _, factory, values = case
    rect = RECTS[rect_name]
    applied = make()
    applied.selection = SELECTIONS[selection_name]()
    assert factory().apply(applied, values)
    np.testing.assert_array_equal(
        _rendered_layer(make, factory, values, selection_name, rect),
        applied.layers[applied.active_index].pixels[rect.slices()],
    )


@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_selection_changes_what_the_hand_rolled_preview_renders(kind, make, case):
    """So the selection cases above cannot pass by the selection doing nothing."""
    _, factory, values = case
    whole = RECTS["whole"]
    for name in ("rect", "mask"):
        assert not np.array_equal(
            _rendered_layer(make, factory, values, name, whole),
            _rendered_layer(make, factory, values, "none", whole),
        )


@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_hand_rolled_preview_touches_nothing(kind, make, case):
    _, factory, values = case
    document = make()
    document.selection = _stripe_selection()
    before_fingerprint = document_fingerprint(document)
    before_pixels = [layer.pixels.copy() for layer in document.layers]
    before_revisions = [layer.revision for layer in document.layers]
    before_undo = len(document.history.undo_items())

    spec = preview_for(factory(), values, document)
    assert isinstance(spec, WindowPreview)
    rendered = spec.render(RECTS["interior"])
    _render(document, spec, RECTS["whole"])

    assert not np.shares_memory(rendered, document.layers[document.active_index].pixels)
    assert document_fingerprint(document) == before_fingerprint
    for layer, pixels in zip(document.layers, before_pixels):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert [layer.revision for layer in document.layers] == before_revisions
    assert len(document.history.undo_items()) == before_undo


def test_switching_pixelate_to_average_mid_dialog_repreviews_with_the_mean(qapp):
    from daubed.ui.operation_dialog import OperationDialog

    pushed = []
    document = _truecolour()
    dialog = OperationDialog(PixelateOperation(), document, None, preview=pushed.append)
    assert isinstance(pushed[-1], WindowPreview)
    nearest = pushed[-1].render(RECTS["whole"])

    dialog._set_value("downsample", "average")
    assert isinstance(pushed[-1], WindowPreview)
    assert not np.array_equal(pushed[-1].render(RECTS["whole"]), nearest)
    dialog.deleteLater()


def test_make_seamless_on_an_image_under_4_px_offers_no_preview_box(qapp):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.ui.operation_dialog import OperationDialog

    def make(side):
        return Document(
            size=Size(side, side),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.full((side, side, 4), 200, dtype=np.uint8), name="L0")],
        )

    tiny = OperationDialog(SeamlessOperation(), make(3), None, preview=lambda spec: None)
    assert tiny.preview_box is None
    big_enough = OperationDialog(SeamlessOperation(), make(4), None, preview=lambda spec: None)
    assert big_enough.preview_box is not None
    tiny.deleteLater()
    big_enough.deleteLater()


def test_an_image_too_small_for_a_seamless_band_previews_nothing():
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    tiny = Document(
        size=Size(3, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.full((3, 3, 4), 200, dtype=np.uint8), name="L0")],
    )
    assert preview_for(SeamlessOperation(), {}, tiny) is None
    assert SeamlessOperation().apply(tiny, {}) is False
