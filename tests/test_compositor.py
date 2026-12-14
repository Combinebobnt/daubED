"""The compositor backends and DocumentCompositor.

The document-model tests' lesson, applied: **every check there saved exactly once**, and both
defects it missed needed a second call to show up. So the tests below that
matter most are the multi-call sequences: invalidate/invalidate/composite,
composite/resize/composite, and a dirty-rect composite over a buffer that
already holds known contents.
"""

import numpy as np
import pytest

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import BlendMode, Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.render.buffers import pack_premultiplied
from daubed.render.composite_indexed import composite_indexed
from daubed.render.composite_rgba import composite_rgba
from daubed.render.compositor import DocumentCompositor
from tests import hard_cases
from tests.display_oracle import assert_display_close, assert_display_matches

SIZE = Size(8, 6)


def make_palette(n: int = 8, transparent=(0,)) -> Palette:
    rng = np.random.default_rng(4242)
    entries = rng.integers(0, 256, size=(n, 4), dtype=np.uint8)
    entries[:, 3] = 255
    for index in transparent:
        entries[index, 3] = 0
    return Palette(entries=entries, trns_length=n)


def make_indexed_doc(size: Size = SIZE, layers: int = 1) -> Document:
    palette = make_palette()
    rng = np.random.default_rng(7)
    stack = [
        Layer(
            pixels=rng.integers(0, len(palette), size=(size.h, size.w), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=size, kind=PixelKind.INDEX8, layers=stack, palette=palette)


def make_rgba_doc(size: Size = SIZE, layers: int = 1) -> Document:
    rng = np.random.default_rng(11)
    stack = [
        Layer(
            pixels=rng.integers(0, 256, size=(size.h, size.w, 4), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(size=size, kind=PixelKind.RGBA8, layers=stack)


# ----------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------


def test_composite_indexed_equals_the_lut_expansion_of_the_flatten():
    doc = make_indexed_doc(layers=3)
    out = np.zeros((SIZE.h, SIZE.w), dtype=np.uint32)
    composite_indexed(doc.layers, doc.size, doc.palette, out)
    expected = doc.palette.lut_premul[save_flatten(doc)]
    np.testing.assert_array_equal(out, expected)


def test_composite_rgba_equals_the_premultiplied_flatten():
    doc = make_rgba_doc(layers=3)
    out = np.zeros((SIZE.h, SIZE.w), dtype=np.uint32)
    composite_rgba(doc.layers, doc.size, out)
    assert_display_close(out, pack_premultiplied(save_flatten(doc)))


def test_an_indexed_document_and_its_rgba_equivalent_composite_within_one_step():
    """The one check neither backend can make about itself. If the two round
    differently, the same picture looks different depending only on which kind
    of document it happens to be stored as, and nothing else would catch it,
    because each backend agrees with its own reference. Within one step rather
    than identical since the RGBA display went float32 (2026-09-24); the
    indexed side is still exact."""
    indexed = make_indexed_doc(layers=2)
    # Expand the indexed document into a straight-RGBA equivalent, one layer
    # at a time, so the *stacking* also has to agree, not just the colours.
    rgba_layers = [
        Layer(pixels=indexed.palette.lut_straight[layer.pixels], name=layer.name)
        for layer in indexed.layers
    ]
    rgba = Document(size=indexed.size, kind=PixelKind.RGBA8, layers=rgba_layers)

    a = np.zeros((SIZE.h, SIZE.w), dtype=np.uint32)
    b = np.zeros((SIZE.h, SIZE.w), dtype=np.uint32)
    composite_indexed(indexed.layers, indexed.size, indexed.palette, a)
    composite_rgba(rgba.layers, rgba.size, b)
    assert_display_close(b, a)


def test_an_index_past_a_short_palette_expands_to_transparent():
    """Real files often have a PLTE shorter than 256. The LUT is padded, so a
    stray index disappears rather than raising or reading out of bounds."""
    palette = make_palette(n=4, transparent=())
    pixels = np.array([[0, 1], [200, 255]], dtype=np.uint8)
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=palette,
    )
    out = np.zeros((2, 2), dtype=np.uint32)
    composite_indexed(doc.layers, doc.size, palette, out)
    assert out[1, 0] == 0
    assert out[1, 1] == 0


def test_backends_touch_only_the_requested_rect():
    """Seeded with a sentinel first, so 'preserved' is distinguishable from
    'never written': over a zeroed buffer the two look identical."""
    doc = make_indexed_doc()
    out = np.full((SIZE.h, SIZE.w), 0xDEADBEEF, dtype=np.uint32)
    rect = Rect(2, 1, 3, 2)
    composite_indexed(doc.layers, doc.size, doc.palette, out, rect)

    outside = np.ones((SIZE.h, SIZE.w), dtype=bool)
    outside[rect.slices()] = False
    assert (out[outside] == 0xDEADBEEF).all()
    assert (out[rect.slices()] != 0xDEADBEEF).any()


def test_an_empty_rect_is_a_no_op_rather_than_an_error():
    doc = make_indexed_doc()
    out = np.full((SIZE.h, SIZE.w), 0xDEADBEEF, dtype=np.uint32)
    composite_indexed(doc.layers, doc.size, doc.palette, out, Rect(0, 0, 0, 0))
    assert (out == 0xDEADBEEF).all()


# ----------------------------------------------------------------------
# DocumentCompositor
# ----------------------------------------------------------------------


def test_first_composite_is_correct_without_an_explicit_invalidate():
    """A freshly allocated buffer is zeroed, which is a valid transparent
    image and therefore indistinguishable from a correct one. The compositor
    must start dirty rather than trust it."""
    doc = make_indexed_doc(layers=2)
    comp = DocumentCompositor(doc)
    image = comp.composite()
    expected = doc.palette.lut_premul[save_flatten(doc)]
    assert image.pixel(3, 2) & 0xFFFFFFFF == expected[2, 3]


def test_composite_clears_the_dirty_rect():
    comp = DocumentCompositor(make_indexed_doc())
    assert comp.dirty_rect is not None
    comp.composite()
    assert comp.dirty_rect is None


def test_successive_invalidates_union_rather_than_replace():
    """Two edits between one pair of paints is the normal case. Replacing
    would drop the first, showing a stale patch under a specific interleaving
    and nowhere else."""
    comp = DocumentCompositor(make_indexed_doc())
    comp.composite()
    comp.invalidate(Rect(0, 0, 2, 2))
    comp.invalidate(Rect(5, 4, 2, 2))
    assert comp.dirty_rect == Rect(0, 0, 7, 6)


def test_both_invalidated_regions_are_actually_recomposited():
    """The union above is the bookkeeping; this is the pixels. Seed the buffer
    with a sentinel, edit two far-apart regions, and check both got redrawn in
    ONE composite call."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF  # sentinel under the whole buffer

    doc.layers[0].pixels[0, 0] = 1
    doc.layers[0].pixels[5, 7] = 2
    comp.invalidate(Rect(0, 0, 1, 1))
    comp.invalidate(Rect(7, 5, 1, 1))
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    assert comp._buffer.array[0, 0] == expected[0, 0]
    assert comp._buffer.array[5, 7] == expected[5, 7]


def test_a_dirty_rect_composite_leaves_the_rest_of_the_buffer_alone():
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF
    # Bypass the fingerprint deliberately: this test is about the dirty rect
    # alone, and a document mutation would force a full recomposite and prove
    # nothing about it.
    comp.invalidate(Rect(1, 1, 2, 2))
    comp.composite()

    untouched = np.ones((SIZE.h, SIZE.w), dtype=bool)
    untouched[Rect(1, 1, 2, 2).slices()] = False
    assert (comp._buffer.array[untouched] == 0xDEADBEEF).all()
    assert (comp._buffer.array[1:3, 1:3] != 0xDEADBEEF).all()


def test_invalidate_clips_to_the_canvas():
    comp = DocumentCompositor(make_indexed_doc())
    comp.composite()
    comp.invalidate(Rect(-5, -5, 100, 100))
    assert comp.dirty_rect == Rect(0, 0, SIZE.w, SIZE.h)


def test_a_stale_fingerprint_forces_a_full_recomposite():
    """The safety net for a missed invalidate(). Mutate the document without
    telling the compositor; it must notice and redraw everything."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    doc.layers[0].pixels[:] = 3
    doc.layers[0].touch()  # bumps revision; deliberately no invalidate() call
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    np.testing.assert_array_equal(comp._buffer.array, expected)


def test_layer_reordering_is_caught_by_the_fingerprint():
    """Reordering changes no uid and no revision, only the sequence. The
    fingerprint is a tuple for exactly this reason."""
    doc = make_indexed_doc(layers=2)
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    doc.layers.reverse()  # not via move_layer(), so doc.revision is untouched too
    comp.composite()
    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


def test_a_blend_mode_change_alone_is_caught_by_the_fingerprint():
    """Nothing about the pixels moves, only how they are combined. The
    fingerprint carries `(uid, revision)` rather than a list of display fields
    precisely so a new field cannot be forgotten here, and `set_field` bumping
    the revision is what makes that true."""
    doc = make_rgba_doc(layers=2)
    comp = DocumentCompositor(doc)
    comp.composite()
    before = comp._buffer.array.copy()

    changed = doc.set_layer_field(1, "blend_mode", BlendMode.DIFFERENCE)
    assert changed is True
    comp.composite()  # deliberately no invalidate() call
    assert not np.array_equal(comp._buffer.array, before)
    assert_display_matches(comp._buffer.array, doc)


@pytest.mark.parametrize(
    "mode",
    [BlendMode.MULTIPLY, BlendMode.OVERLAY, BlendMode.SOFT_LIGHT],
    ids=lambda m: m.value,
)
def test_a_dirty_rect_composite_with_a_blend_mode_matches_the_whole_canvas(mode):
    """Every separable mode is per-pixel, which is the property that lets the
    compositor repaint a region rather than the document. A mode that consulted
    its neighbours would produce a seam at the dirty rect's edge and nothing
    else in this suite would catch it.

    Pinned against `save_flatten` rather than against a full composite of the
    same document. Comparing the backend to itself is self-consistent, so it
    would pass unchanged even if the backend dropped blend modes entirely:
    the whole-canvas and the rect would simply be wrong together.
    """
    doc = make_rgba_doc(layers=3)
    doc.set_layer_field(1, "blend_mode", mode)
    doc.set_layer_field(2, "blend_mode", mode)
    doc.set_layer_field(2, "opacity", 0.6)
    truth = pack_premultiplied(save_flatten(doc))

    comp = DocumentCompositor(doc)
    comp.composite()
    assert_display_close(comp._buffer.array, truth)
    whole = comp._buffer.array.copy()

    rect = Rect(2, 1, 4, 3)
    comp._buffer.array[:] = 0xDEADBEEF
    comp.invalidate(rect)
    comp.composite()
    assert_display_close(comp._buffer.array[rect.slices()], truth[rect.slices()])
    # Against the backend's own whole-canvas result the rect is exact: a
    # per-pixel mode leaves no seam at all, not a within-tolerance one.
    np.testing.assert_array_equal(
        comp._buffer.array[rect.slices()], whole[rect.slices()]
    )


def test_a_palette_edit_is_caught_by_the_fingerprint():
    """Palette is frozen and value-immutable, so an edit swaps the object. The
    pixels do not change at all (only their colours), so nothing else in the
    fingerprint would move."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    before = comp._buffer.array.copy()

    doc.palette = doc.palette.with_entry(1, (255, 0, 255, 255))
    comp.composite()
    assert not np.array_equal(comp._buffer.array, before)
    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


def test_composite_then_resize_then_composite():
    """The use-after-resize sequence, not just 'resize reallocates'. A single
    composite could never catch a compositor that kept a stale buffer."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    assert comp.size == SIZE

    bigger = Size(12, 10)
    doc.size = bigger
    rng = np.random.default_rng(99)
    doc.layers = [
        Layer(
            pixels=rng.integers(
                0, len(doc.palette), size=(bigger.h, bigger.w), dtype=np.uint8
            )
        )
    ]
    image = comp.composite()

    assert comp.size == bigger
    assert image.width() == bigger.w and image.height() == bigger.h
    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


def test_scratch_reuse_does_not_corrupt_a_differently_shaped_rect():
    """One canvas-sized index buffer backs every rect through a view.
    Alternating rect shapes is what would expose a view that kept a previous
    rect's shape or a stale region leaking into the next one."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    expected = doc.palette.lut_premul[save_flatten(doc)]

    for rect in (Rect(0, 0, 3, 2), Rect(2, 1, 5, 4), Rect(0, 0, 3, 2), doc.rect):
        comp._buffer.array[:] = 0xDEADBEEF
        comp.invalidate(rect)
        comp.composite()
        np.testing.assert_array_equal(
            comp._buffer.array[rect.slices()], expected[rect.slices()]
        )


def test_rgba_document_composites_through_the_compositor():
    doc = make_rgba_doc(layers=2)
    comp = DocumentCompositor(doc)
    comp.composite()
    assert_display_matches(comp._buffer.array, doc)


def test_an_indexed_document_without_a_palette_is_refused():
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    doc.palette = None
    with pytest.raises(ValueError, match="must have a palette"):
        comp.composite()


# ----------------------------------------------------------------------
# Precise invalidation: invalidate(accounts_for=...)
#
# The negative controls come first deliberately. A compositor that ignored
# `accounts_for` entirely would pass every positive test here (it would just be
# slow), so what has to be pinned is the *narrowing*, and what has to be pinned
# hardest is that it does not narrow when it must not.
# ----------------------------------------------------------------------


def _dab(comp, doc, layer_index=0, at=(0, 0), value=3, acknowledge=True):
    """Edit one pixel the way a paint tool would, optionally accounting for it."""
    layer = doc.layers[layer_index]
    layer.pixels[at[1], at[0]] = value
    layer.touch()
    comp.invalidate(
        Rect(at[0], at[1], 1, 1), accounts_for=layer if acknowledge else None
    )


def test_negative_control_acknowledging_nothing_still_recomposites_everything():
    """The behaviour before `accounts_for` existed, unchanged. Seeded with a
    sentinel outside the invalidated pixel so 'redrawn' is distinguishable from
    'happened to already be right'."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    _dab(comp, doc, acknowledge=False)
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    np.testing.assert_array_equal(comp._buffer.array, expected)


def test_negative_control_acknowledging_the_wrong_layer_recomposites_everything():
    """The dangerous case: an acknowledgement that is *present* but names a
    layer other than the one that changed. The prediction must miss."""
    doc = make_indexed_doc(layers=2)
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    doc.layers[0].pixels[0, 0] = 3
    doc.layers[0].touch()
    comp.invalidate(Rect(0, 0, 1, 1), accounts_for=doc.layers[1])  # wrong layer
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    np.testing.assert_array_equal(comp._buffer.array, expected)


def test_negative_control_a_stale_acknowledged_revision_recomposites_everything():
    """Acknowledging the right layer at the *wrong* revision: the shape a
    caller that invalidates before it touches would produce."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    layer = doc.layers[0]
    layer.pixels[0, 0] = 3
    comp.invalidate(Rect(0, 0, 1, 1), accounts_for=layer)  # before touch()
    layer.touch()
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    np.testing.assert_array_equal(comp._buffer.array, expected)


def test_an_acknowledged_pixel_edit_keeps_its_narrow_rect():
    """The positive case. The rest of the buffer keeps its sentinel, which is
    what proves no full recomposite happened. A timing assertion would flake
    and prove less."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    _dab(comp, doc, at=(4, 3))
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    assert comp._buffer.array[3, 4] == expected[3, 4]
    untouched = np.ones((SIZE.h, SIZE.w), dtype=bool)
    untouched[3, 4] = False
    assert (comp._buffer.array[untouched] == 0xDEADBEEF).all()


def test_a_multi_segment_stroke_keeps_its_narrow_rect_throughout():
    """The accumulating case, which is the real one: a stroke touches its layer
    once per segment, so several acknowledgements pile up between two paints.
    Keying by uid with the latest revision winning is what makes this work:
    an acknowledgement list that kept the older pairs would predict a revision
    the layer has moved past and fall back to a full recomposite silently.

    This is also the Perf verification: an event assertion rather than a timer.
    """
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    stroke = [(1, 1), (2, 1), (3, 1), (4, 1)]
    for x, y in stroke:
        _dab(comp, doc, at=(x, y), value=5)
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    painted = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    for x, y in stroke:
        painted[y, x] = True
    np.testing.assert_array_equal(comp._buffer.array[painted], expected[painted])
    assert (comp._buffer.array[~painted] == 0xDEADBEEF).all()


def test_acknowledgements_do_not_survive_the_composite_that_consumed_them():
    """A second edit with no acknowledgement of its own must not be covered by
    the previous one."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()

    _dab(comp, doc, at=(1, 1))
    comp.composite()
    assert comp._acknowledged == {}

    comp._buffer.array[:] = 0xDEADBEEF
    _dab(comp, doc, at=(2, 2), acknowledge=False)
    comp.composite()
    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


@pytest.mark.parametrize(
    "change", ["reorder", "palette", "document-revision", "resize"]
)
def test_a_document_level_change_is_never_narrowed_by_an_acknowledgement(change):
    """An acknowledgement covers one layer's pixels and nothing else. Every
    other axis of the fingerprint must still force the full recomposite, even
    when a legitimate pixel edit is acknowledged in the same batch."""
    doc = make_indexed_doc(layers=2)
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    _dab(comp, doc, at=(0, 0))  # a genuine, correctly acknowledged edit
    if change == "reorder":
        doc.move_layer(0, 1)
    elif change == "palette":
        doc.palette = doc.palette.with_entry(1, (255, 0, 255, 255))
    elif change == "document-revision":
        doc.set_layer_field(1, "name", "renamed")
    else:
        bigger = Size(12, 10)
        rng = np.random.default_rng(5)
        doc.size = bigger
        doc.layers = [
            Layer(
                pixels=rng.integers(
                    0, len(doc.palette), size=(bigger.h, bigger.w), dtype=np.uint8
                )
            )
        ]
    comp.composite()

    expected = doc.palette.lut_premul[save_flatten(doc)]
    np.testing.assert_array_equal(comp._buffer.array, expected)


def test_an_acknowledgement_with_an_empty_rect_is_not_recorded():
    """A rect entirely off-canvas clips to empty, so there is nothing to
    redraw. Recording the acknowledgement anyway would let a caller narrow a
    change it did not describe."""
    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    layer = doc.layers[0]
    layer.pixels[:] = 3
    layer.touch()
    comp.invalidate(Rect(-50, -50, 10, 10), accounts_for=layer)
    assert comp._acknowledged == {}
    comp.composite()

    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


def test_undoing_a_stroke_reaches_the_screen():
    """The one interaction neither suite covers on its own: every history test
    asserts on `layer.pixels`, and every other compositor test drives
    `invalidate` by hand. `SnapshotItem` bumps the layer's revision on restore
    rather than putting the stored one back precisely so this works: an
    undone layer that read as unchanged would leave the painted pixels on
    screen with the model saying they are gone."""
    from daubed.core.history import commands

    doc = make_indexed_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    clean = comp._buffer.array.copy()

    layer = doc.layers[0]
    before = layer.clone_content()
    layer.pixels[2, 3] = 5
    layer.touch()
    comp.invalidate(Rect(3, 2, 1, 1), accounts_for=layer)
    commands.record_snapshot(doc, before, 0, description="Pencil")
    comp.composite()
    assert not np.array_equal(comp._buffer.array, clean)

    doc.history.undo(doc)
    comp.composite()  # deliberately no invalidate: the fingerprint must catch it
    np.testing.assert_array_equal(comp._buffer.array, clean)
    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


def test_two_undone_diffs_on_different_layers_composite_as_one_narrow_rect():
    """Two acknowledged invalidates with no composite between them, one per
    layer, the shape of two undo presses whose paint has not happened yet:
    the rects union, both acknowledgements survive, and the one composite
    that follows is narrow and byte-identical to a fresh compositor's."""
    from daubed.core.history import commands

    doc = make_rgba_doc(size=Size(24, 16), layers=3)
    doc.layers[1].blend_mode = BlendMode.SCREEN
    doc.layers[2].opacity = 0.5
    comp = DocumentCompositor(doc)
    comp.composite()
    edits = [(0, Rect(1, 1, 5, 4)), (2, Rect(14, 9, 7, 5))]
    for index, rect in edits:
        layer = doc.layers[index]
        stored = layer.pixels[rect.slices()].reshape(rect.area, 4).copy()
        layer.pixels[rect.slices()] = (200, 30, 90, 255)
        layer.touch()
        comp.invalidate(rect, accounts_for=layer)
        commands.record_pixel_diff(doc, rect, None, stored, index, description="Pencil")
        comp.composite()

    rects = []
    real = comp._composite_rect

    def recording(rect):
        rects.append(rect)
        real(rect)

    comp._composite_rect = recording
    union = edits[0][1].union(edits[1][1])
    for step in (doc.history.undo, doc.history.redo):
        rects.clear()
        for _ in edits:
            uid, rect = step(doc).damage
            comp.invalidate(rect, accounts_for=doc.layers[doc.layer_index_by_uid(uid)])
        assert set(comp._acknowledged) == {doc.layers[i].uid for i, _ in edits}
        comp.composite()

        assert rects == [union]
        fresh = DocumentCompositor(doc)
        fresh.composite()
        np.testing.assert_array_equal(comp._buffer.array, fresh._buffer.array)


def test_an_acknowledged_rgba_stroke_keeps_its_narrow_rect():
    """The RGBA path is the one the measurement is about: a full recomposite
    of a two-layer 1024x1024 RGBA document is about 20 ms against 0.05 ms for
    a small rect (measured 2026-09-28)."""
    doc = make_rgba_doc(layers=2)
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    layer = doc.layers[1]
    layer.pixels[2, 5] = (10, 200, 30, 255)
    layer.touch()
    comp.invalidate(Rect(5, 2, 1, 1), accounts_for=layer)
    comp.composite()

    assert_display_matches(comp._buffer.array, doc, rect=Rect(5, 2, 1, 1))
    untouched = np.ones((SIZE.h, SIZE.w), dtype=bool)
    untouched[2, 5] = False
    assert (comp._buffer.array[untouched] == 0xDEADBEEF).all()


# ----------------------------------------------------------------------
# Structural acknowledgements: a list change nobody can see
#
# Same sentinel method: a buffer still full of 0xDEADBEEF after the composite
# is what proves nothing was recomposited.
# ----------------------------------------------------------------------


def _settled(doc: Document) -> DocumentCompositor:
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF
    return comp


def test_an_acknowledged_invisible_insert_recomposites_nothing():
    doc = make_rgba_doc(layers=2)
    comp = _settled(doc)
    blank = doc.blank_layer()
    doc.add_layer(blank, 1)

    comp.invalidate(inserted=[blank])
    comp.composite()

    assert (comp._buffer.array == 0xDEADBEEF).all()


def test_an_acknowledged_invisible_removal_and_move_recomposite_nothing():
    doc = make_rgba_doc(layers=3)
    hidden = doc.layers[1]
    hidden.set_visible(False)
    comp = _settled(doc)

    doc.move_layer(1, 2)
    comp.invalidate(inserted=[hidden], removed=[hidden])
    comp.composite()
    assert (comp._buffer.array == 0xDEADBEEF).all()

    doc.remove_layer(2)
    comp.invalidate(removed=[hidden])
    comp.composite()
    assert (comp._buffer.array == 0xDEADBEEF).all()


def test_two_acknowledged_inserts_between_composites_recomposite_nothing():
    """**Named control, with the next test.** One acknowledgement is one
    document revision. Red with `_predicted_fingerprint` advancing the
    revision by one however many changes it replays; the next test is red
    with it advancing by more than their count."""
    doc = make_rgba_doc(layers=2)
    comp = _settled(doc)
    for index in (1, 3):
        blank = doc.blank_layer()
        doc.add_layer(blank, index)
        comp.invalidate(inserted=[blank])
    comp.composite()

    assert (comp._buffer.array == 0xDEADBEEF).all()


def test_negative_control_an_insert_with_an_extra_revision_recomposites_everything():
    doc = make_rgba_doc(layers=2)
    comp = _settled(doc)
    blank = doc.blank_layer()
    doc.add_layer(blank, 1)
    doc.touch()

    comp.invalidate(inserted=[blank])
    comp.composite()

    assert_display_matches(comp._buffer.array, doc)


def test_negative_control_an_unacknowledged_insert_recomposites_everything():
    doc = make_rgba_doc(layers=2)
    comp = _settled(doc)
    doc.add_layer(doc.blank_layer(), 1)

    comp.invalidate(Rect(0, 0, 1, 1))
    comp.composite()

    assert_display_matches(comp._buffer.array, doc)


def test_negative_control_an_insert_plus_a_second_unacknowledged_change_is_full():
    """The acknowledgement covers the list change and nothing else: a pixel
    edit alongside it with no `accounts_for` must still force the full
    recomposite."""
    doc = make_rgba_doc(layers=2)
    comp = _settled(doc)
    blank = doc.blank_layer()
    doc.add_layer(blank, 1)
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    doc.layers[0].touch()

    comp.invalidate(inserted=[blank])
    comp.composite()

    assert_display_matches(comp._buffer.array, doc)


def test_a_structural_acknowledgement_does_not_survive_its_composite():
    doc = make_rgba_doc(layers=2)
    comp = _settled(doc)
    blank = doc.blank_layer()
    doc.add_layer(blank, 1)
    comp.invalidate(inserted=[blank])
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF

    doc.touch()
    comp.composite()

    assert_display_matches(comp._buffer.array, doc)


# ----------------------------------------------------------------------
# Field acknowledgements: opacity, blend mode and visibility redraw only
# where the layer has coverage
# ----------------------------------------------------------------------

BLOCK = Rect(300, 500, 64, 64)


def _block_doc(size: Size = Size(1024, 1024)) -> Document:
    """An opaque random background under a layer holding one 64x64 block,
    the rest of it fully transparent."""
    rng = np.random.default_rng(31)
    under = rng.integers(0, 256, size=(size.h, size.w, 4), dtype=np.uint8)
    under[:, :, 3] = 255
    top = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    top[BLOCK.slices()] = rng.integers(0, 256, size=(BLOCK.h, BLOCK.w, 4))
    top[BLOCK.slices()][:, :, 3] |= 1
    doc = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=under, name="Under"), Layer(pixels=top, name="Top")],
    )
    doc.active_index = 1
    return doc


def _recording(comp: DocumentCompositor) -> list[Rect]:
    rects = []
    real = comp._composite_rect

    def recording(rect):
        rects.append(rect)
        real(rect)

    comp._composite_rect = recording
    return rects


def _field(comp, doc, name, value, index=1):
    """Change a display field through the recorded command and acknowledge it
    the way the window does, from the item's own damage claim."""
    from daubed.core.history import commands

    assert commands.set_layer_field(doc, index, name, value)
    damage = doc.history.undo_items()[-1].damage
    comp.invalidate(field_change=doc.layers[doc.layer_index_by_uid(damage.uid)])


def _fresh(doc: Document) -> np.ndarray:
    fresh = DocumentCompositor(doc)
    fresh.composite()
    return fresh._buffer.array


# Control: reverted by dropping `+ self._field_steps` from the prediction;
# the fingerprint then misses and the composite is the whole canvas, red.
@pytest.mark.parametrize(
    "name, value",
    [("opacity", 0.37), ("blend_mode", BlendMode.MULTIPLY), ("visible", False)],
)
def test_a_display_field_change_composites_only_the_layers_coverage(name, value):
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    rects = _recording(comp)

    _field(comp, doc, name, value)
    comp.composite()

    assert rects == [BLOCK]
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


@pytest.mark.parametrize("mode", list(BlendMode), ids=lambda m: m.name)
def test_a_field_change_under_every_blend_mode_matches_the_reference(mode):
    """The block layer in `mode`, with a semi-transparent Screen layer over
    it, so the narrow redraw runs through the float path on both sides."""
    doc = _block_doc(Size(700, 640))
    rng = np.random.default_rng(5)
    over = rng.integers(0, 256, size=(640, 700, 4), dtype=np.uint8)
    doc.add_layer(Layer(pixels=over, name="Over"), 2)
    doc.set_layer_field(2, "blend_mode", BlendMode.SCREEN)
    doc.set_layer_field(1, "blend_mode", mode)
    comp = DocumentCompositor(doc)
    comp.composite()
    rects = _recording(comp)

    _field(comp, doc, "opacity", 0.61)
    comp.composite()

    assert rects == [BLOCK]
    assert_display_matches(comp._buffer.array, doc)


def test_several_ticks_between_two_paints_stay_narrow():
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    rects = _recording(comp)

    for value in (0.9, 0.8, 0.7):
        _field(comp, doc, "opacity", value)
    _field(comp, doc, "blend_mode", BlendMode.SCREEN)
    comp.composite()

    assert rects == [BLOCK]
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


def test_undo_and_redo_of_a_field_change_are_narrow_too():
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    _field(comp, doc, "opacity", 0.4)
    comp.composite()
    rects = _recording(comp)

    for step in (doc.history.undo, doc.history.redo):
        rects.clear()
        item = step(doc)
        comp.invalidate(field_change=doc.layers[doc.layer_index_by_uid(item.damage.uid)])
        comp.composite()
        assert rects == [BLOCK]
        np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


# Control: reverted by treating every field ack as chained; the stroke outside
# the block then stays stale on screen, red.
def test_an_unacknowledged_pixel_edit_before_a_field_ack_is_a_full_recomposite():
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    rects = _recording(comp)

    layer = doc.layers[1]
    layer.pixels[10:20, 10:20] = (255, 0, 0, 255)
    layer.touch()  # and no invalidate: the bug this must survive
    _field(comp, doc, "opacity", 0.5)
    comp.composite()

    covered = rects[0]
    for rect in rects[1:]:
        covered = covered.union(rect)
    assert covered == doc.rect
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


# Control: reverted by removing the pixel ack's union into the coverage cache;
# the stroke outside the old bbox is then missed by the next tick, red.
def test_a_stroke_outside_the_coverage_is_redrawn_by_the_next_field_ticks():
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.9)
    comp.composite()

    stroke = Rect(700, 100, 12, 9)
    layer = doc.layers[1]
    layer.pixels[stroke.slices()] = (10, 250, 40, 255)
    layer.touch()
    comp.invalidate(stroke, accounts_for=layer)
    _field(comp, doc, "opacity", 0.6)
    comp.composite()
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))

    rects = _recording(comp)
    _field(comp, doc, "opacity", 0.3)
    comp.composite()

    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))
    assert rects == [BLOCK.union(stroke)]


def test_a_field_change_on_a_layer_with_no_coverage_recomposites_nothing():
    doc = _block_doc()
    doc.layers[1].pixels[...] = 0
    comp = _settled(doc)

    _field(comp, doc, "opacity", 0.5)
    comp.composite()

    assert (comp._buffer.array == 0xDEADBEEF).all()


def test_a_field_change_on_an_indexed_document_recomposites_everything():
    doc = make_indexed_doc(layers=2)
    comp = _settled(doc)

    _field(comp, doc, "visible", False)
    comp.composite()

    np.testing.assert_array_equal(
        comp._buffer.array, doc.palette.lut_premul[save_flatten(doc)]
    )


def test_a_field_ack_plus_an_unacknowledged_document_change_is_full():
    doc = _block_doc()
    comp = _settled(doc)

    _field(comp, doc, "opacity", 0.5)
    doc.touch()
    comp.composite()

    assert not (comp._buffer.array == 0xDEADBEEF).any()
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


def test_a_prediction_miss_drops_every_cached_coverage():
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.5)
    comp.composite()
    assert comp._coverage

    doc.touch()
    comp.composite()

    assert comp._coverage == {}


# ----------------------------------------------------------------------
# The split cache: the layers below and above a field-changed layer, kept
# ----------------------------------------------------------------------

SPLIT_SIZE = Size(48, 40)


@pytest.fixture
def small_bands(monkeypatch):
    """Bands of 4 rows at SPLIT_SIZE's width, and no single-call shortcut,
    so a small canvas takes the split path in 10 bands."""
    from daubed.render import compositor as module

    monkeypatch.setattr(module, "BAND_PIXELS", 4 * SPLIT_SIZE.w)
    monkeypatch.setattr(module, "SINGLE_CALL_BANDS", 1)
    return 10


@pytest.fixture
def loads(monkeypatch):
    """How many layer bands `fast_rgba` loads into float planes."""
    from daubed.render import fast_rgba

    calls = []
    real = fast_rgba._load

    def counting(plane, px, opacity):
        calls.append(1)
        real(plane, px, opacity)

    monkeypatch.setattr(fast_rgba, "_load", counting)
    return calls


def _split_doc(above_modes, below: int = 2, seed: int = 3) -> Document:
    """An opaque bottom, `below - 1` more dense layers, the split layer (the
    active one), then one dense layer per entry of `above_modes`."""
    rng = np.random.default_rng(seed)
    h, w = SPLIT_SIZE.h, SPLIT_SIZE.w
    layers = []
    for index in range(below + 1 + len(above_modes)):
        px = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        px[:, :, 3] = np.maximum(px[:, :, 3], 20)
        if index == 0:
            px[:, :, 3] = 255
        layers.append(Layer(pixels=px, name=f"L{index}"))
    for layer, mode in zip(layers[below + 1 :], above_modes):
        layer.blend_mode = mode
    doc = Document(size=SPLIT_SIZE, kind=PixelKind.RGBA8, layers=layers)
    doc.active_index = below
    return doc


def _assert_display_and_alpha(comp, doc):
    assert_display_matches(comp._buffer.array, doc)
    expected = pack_premultiplied(save_flatten(doc))
    np.testing.assert_array_equal(comp._buffer.array >> 24, expected >> 24)


@pytest.mark.parametrize("mode", list(BlendMode), ids=lambda mode: mode.value)
def test_nested_groups_match_the_reference_and_one_call(small_bands, mode):
    # Each blend mode is exercised on both a group and a leaf. Move the
    # opacity and leaf visibility fixtures on alongside them.
    modes = list(BlendMode)
    rng = np.random.default_rng(301 + modes.index(mode))
    doc = _split_doc([BlendMode.NORMAL] * 5, seed=int(rng.integers(1, 1000)))
    outer = LayerGroup(next_uid(), "Outer", opacity=0.6)
    middle = LayerGroup(next_uid(), "Middle", parent=outer.uid, blend_mode=mode, opacity=0.73)
    inner = LayerGroup(next_uid(), "Inner", parent=middle.uid, opacity=0.25)
    hidden = LayerGroup(next_uid(), "Hidden", parent=outer.uid, visible=False)
    doc.layer_groups = outer, middle, inner, hidden
    for layer, group in zip(doc.layers[1:7], [outer, middle, inner, inner, middle, hidden]):
        layer.set_group(group.uid)
    for layer in doc.layers[1:]:
        layer.opacity = float(rng.choice([0.25, 0.6, 0.999, 1.0]))
        layer.blend_mode = modes[int(rng.integers(len(modes)))]
    doc.layers[4].blend_mode = mode
    doc.layers[5].visible = False
    doc.layers[0].pixels[:, :, 3] //= 2
    doc.validate()

    comp = DocumentCompositor(doc)
    comp.composite()
    _assert_display_and_alpha(comp, doc)
    unbanded = np.empty_like(comp._buffer.array)
    composite_rgba(doc.layers, doc.size, unbanded, groups=doc.layer_groups)
    np.testing.assert_array_equal(comp._buffer.array, unbanded)


def test_indexed_display_and_index_buffer_omit_hidden_group_members(small_bands):
    doc = _t5_doc(SPLIT_SIZE, layers=2)
    group = LayerGroup(next_uid(), "Hidden", visible=False)
    doc.layers[1].set_group(group.uid)
    doc.layer_groups = (group,)
    doc.layers[0].pixels[:] = 2
    doc.layers[0].pixels[:, 0] = 5
    doc.layers[1].pixels[:] = 3
    doc.validate()

    comp = DocumentCompositor(doc)
    comp.composite()
    np.testing.assert_array_equal(comp.indices, doc.layers[0].pixels)
    np.testing.assert_array_equal(comp._buffer.array, doc.palette.lut_premul[comp.indices])


def test_a_group_field_edit_recomposites_without_explicit_invalidation(small_bands):
    doc = _split_doc([BlendMode.NORMAL] * 2)
    group = LayerGroup(next_uid(), "Pass Through")
    doc.layers[2].set_group(group.uid)
    doc.layer_groups = (group,)
    comp = DocumentCompositor(doc)
    comp.composite()
    # Start with a real cache: a fully inlined group is still a flat stack.
    _field(comp, doc, "opacity", 0.8, index=2)
    comp.composite()
    assert comp.split_cache_nbytes > 0
    before = comp._buffer.array.copy()
    serial = comp.serial

    doc.set_document_field("layer_groups", (group.with_field("opacity", 0.25),))
    comp.composite()
    assert comp.serial > serial
    assert not np.array_equal(comp._buffer.array, before)
    assert comp.split_cache_nbytes == 0
    _assert_display_and_alpha(comp, doc)


@pytest.mark.parametrize("group_kind", ["flat", "inlined", "isolated", "hidden"])
def test_only_stacks_compiled_to_the_same_layers_can_use_the_split_cache(small_bands, group_kind):
    doc = _split_doc([BlendMode.NORMAL] * 2)
    if group_kind != "flat":
        group = LayerGroup(
            next_uid(), "Group", visible=group_kind != "hidden",
            blend_mode=BlendMode.MULTIPLY if group_kind == "isolated" else None,
        )
        doc.layers[2].set_group(group.uid)
        doc.layers[3].set_group(group.uid)
        doc.layer_groups = (group,)
    comp = DocumentCompositor(doc)
    comp.composite()

    for opacity in (0.8, 0.6):
        _field(comp, doc, "opacity", opacity, index=2)
        comp.composite()
        _assert_display_and_alpha(comp, doc)
        assert (comp.split_cache_nbytes > 0) == (group_kind in ("flat", "inlined"))


# Control: reverted by making `_composite_split` decline every composite; the
# second tick then loads all six layers per band, red.
def test_the_second_tick_loads_only_the_split_layer(small_bands, loads):
    doc = _split_doc([BlendMode.NORMAL] * 3)
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.8, index=2)
    comp.composite()

    loads.clear()
    _field(comp, doc, "opacity", 0.6, index=2)
    comp.composite()

    assert len(loads) == small_bands
    assert comp.split_cache_nbytes > 0
    _assert_display_and_alpha(comp, doc)


def test_non_normal_above_reloads_them_and_matches_the_uncached_path(small_bands, loads):
    modes = [BlendMode.NORMAL, BlendMode.MULTIPLY, BlendMode.SCREEN]
    doc = _split_doc(modes)
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.8, index=2)
    comp.composite()

    loads.clear()
    _field(comp, doc, "blend_mode", BlendMode.OVERLAY, index=2)
    comp.composite()

    assert len(loads) == small_bands * (1 + len(modes))
    assert comp.split_cache_nbytes > 0
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


def test_the_split_cache_holds_float_planes_for_both_halves(small_bands):
    doc = _split_doc([BlendMode.NORMAL] * 2)
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.7, index=2)
    comp.composite()

    split = comp._split
    assert all(p.dtype == np.float32 for p in split.below + split.above)
    assert comp.split_cache_nbytes == 2 * SPLIT_SIZE.w * SPLIT_SIZE.h * 4 * 4


# Control: reverted by passing the whole stack to `finalise` as its tie layers;
# the hidden opaque layer then adds coverage at every tie, red.
@pytest.mark.parametrize("seed", range(6))
def test_random_stacks_through_the_split_path_match_the_reference(small_bands, seed):
    rng = np.random.default_rng(100 + seed)
    modes = list(BlendMode)
    doc = _split_doc(
        [modes[i] for i in rng.integers(0, len(modes), 3)],
        below=int(rng.integers(1, 4)),
        seed=seed,
    )
    split = doc.active_index
    for index, layer in enumerate(doc.layers):
        if index not in (0, split):
            layer.blend_mode = modes[int(rng.integers(0, len(modes)))]
            layer.opacity = float(rng.choice([1.0, 0.6, 0.25, 0.999]))
    # A hidden opaque layer, and an opaque split layer that ticks to 0.5,
    # which puts every pixel it covers on an alpha tie.
    hidden = doc.layers[1 + seed % (len(doc.layers) - 1)]
    if hidden is not doc.layers[split]:
        hidden.pixels[:, :, 3] = 255
        hidden.visible = False
    doc.layers[split].pixels[:, :, 3] = 255
    comp = DocumentCompositor(doc)
    heard = []
    comp.split_cache_listener = lambda: heard.append(1)
    comp.composite()

    for name, value in (
        ("opacity", 0.8),
        ("opacity", 0.5),
        ("blend_mode", modes[1 + seed % (len(modes) - 1)]),
        ("visible", False),
        ("visible", True),
    ):
        _field(comp, doc, name, value, index=split)
        comp.composite()
        _assert_display_and_alpha(comp, doc)
    # The opaque bottom layer is always below, so every tick takes the cache.
    assert len(heard) == 5


def test_a_hidden_opaque_layer_does_not_count_at_a_tie(small_bands):
    """The tie filter's own case, deterministic: Normal all the way up so the
    cached "over" runs, a hidden opaque layer above, and a tie everywhere."""
    doc = _split_doc([BlendMode.NORMAL] * 2)
    doc.layers[0].pixels[:, :, 3] = 0
    doc.layers[1].pixels[:, :, 3] = 0
    doc.layers[2].pixels[:, :, 3] = 255
    doc.layers[3].pixels[:, :, 3] = 255
    doc.layers[3].visible = False
    doc.layers[4].pixels[:, :, 3] = 0
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.8, index=2)
    comp.composite()
    _field(comp, doc, "opacity", 0.5, index=2)
    comp.composite()
    _assert_display_and_alpha(comp, doc)


# Control: reverted by skipping the key comparison in `_drop_stale_split`;
# the stale below planes then show, red.
def test_editing_a_layer_below_between_ticks_shows_no_stale_pixels(small_bands):
    doc = _split_doc([BlendMode.NORMAL] * 2)
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.8, index=2)
    comp.composite()

    below = doc.layers[1]
    below.pixels[5:30, 4:40] = (250, 10, 10, 255)
    below.touch()
    comp.invalidate(Rect(4, 5, 36, 25), accounts_for=below)
    _field(comp, doc, "opacity", 0.6, index=2)
    comp.composite()

    np.testing.assert_array_equal(comp._buffer.array >> 24, _fresh(doc) >> 24)
    _assert_display_and_alpha(comp, doc)


def test_a_cache_over_the_cap_is_not_built(small_bands, monkeypatch):
    from daubed.render import compositor as module

    monkeypatch.setattr(module, "SPLIT_CACHE_MAX_BYTES", 1000)
    doc = _split_doc([BlendMode.NORMAL] * 2)
    comp = DocumentCompositor(doc)
    comp.composite()
    for value in (0.8, 0.6):
        _field(comp, doc, "opacity", value, index=2)
        comp.composite()
        assert comp.split_cache_nbytes == 0
        _assert_display_and_alpha(comp, doc)


def test_the_listener_hears_each_composite_that_uses_the_cache(small_bands):
    doc = _split_doc([BlendMode.NORMAL] * 2)
    comp = DocumentCompositor(doc)
    heard = []
    comp.split_cache_listener = lambda: heard.append(1)
    comp.composite()
    assert heard == []
    for value in (0.8, 0.6, 0.4):
        _field(comp, doc, "opacity", value, index=2)
        comp.composite()
    assert heard == [1, 1, 1]

    comp.release_split_cache()
    assert comp.split_cache_nbytes == 0
    _field(comp, doc, "opacity", 0.3, index=2)
    comp.composite()
    _assert_display_and_alpha(comp, doc)


def test_a_small_coverage_builds_no_cache():
    """Below `SINGLE_CALL_BANDS` bands a recomposite is already cheap."""
    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.5)
    comp.composite()
    assert comp.split_cache_nbytes == 0


# ----------------------------------------------------------------------
# Banding: a large rect is composited in row bands
# ----------------------------------------------------------------------

#: Tall and odd, so no band size used below divides it evenly.
BAND_SIZE = Size(11, 23)
BAND_RECTS = {
    "full": Rect.from_size(BAND_SIZE),
    # w=5 at 37 pixels per band is 7 rows, so 19 rows is 7+7+5.
    "sub": Rect(3, 2, 5, 19),
}


def _banding_doc(kind: str, layers: int) -> Document:
    if kind == "rgba":
        doc = make_rgba_doc(BAND_SIZE, layers)
        if layers > 1:
            # Off the single-layer short-circuit and through the float path.
            doc.set_layer_field(1, "blend_mode", BlendMode.MULTIPLY)
            doc.set_layer_field(2, "opacity", 0.6)
        return doc
    transparent = {"t0": (0,), "t5": (5,), "t0and5": (0, 5)}[kind]
    doc = make_indexed_doc(BAND_SIZE, layers)
    doc.palette = make_palette(transparent=transparent)
    return doc


@pytest.mark.parametrize("band_pixels", [37, 17, 5, 1 << 20])
@pytest.mark.parametrize("rect_name", sorted(BAND_RECTS))
@pytest.mark.parametrize("layers", [1, 3])
@pytest.mark.parametrize("kind", ["rgba", "t0", "t5", "t0and5"])
def test_a_banded_composite_is_byte_identical_to_one_call(
    monkeypatch, kind, layers, rect_name, band_pixels
):
    """Band sizes are chosen so bands are uneven and the last one is short:
    37 pixels is 3 rows of the full width (23 = 7*3 + 2), 5 is fewer pixels
    than one row, so it clamps to single-row bands wider than the budget, and
    1 << 20 is the degenerate single band. The buffer is poisoned first, so a
    row no band covered reads as the sentinel rather than as a plausible zero.
    "t0and5" has two transparent indices, which takes `flatten_indices` off its
    sentinel fast path, so both of its loops are banded too.

    Indexed is pinned to the reference byte for byte. RGBA is pinned byte for
    byte to one unbanded call of its own backend, and to the reference within
    the display tolerance."""
    from daubed.render import compositor as module

    doc = _banding_doc(kind, layers)
    if doc.kind is PixelKind.INDEX8:
        truth = doc.palette.lut_premul[save_flatten(doc)]
    else:
        assert_display_matches(_one_call_composite(doc), doc)
        truth = _one_call_composite(doc)
    rect = BAND_RECTS[rect_name]

    monkeypatch.setattr(module, "BAND_PIXELS", band_pixels)
    comp = DocumentCompositor(doc)
    if rect != doc.rect:
        comp.composite()
        comp.invalidate(rect)
    comp._buffer.array[:] = 0xDEADBEEF

    bands = []
    for name in ("composite_indexed", "composite_rgba"):
        real = getattr(module, name)

        def record(*args, _real=real, **kwargs):
            bands.append(args[-2])
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, record)
    comp.composite()

    np.testing.assert_array_equal(comp._buffer.array[rect.slices()], truth[rect.slices()])
    outside = np.ones((BAND_SIZE.h, BAND_SIZE.w), dtype=bool)
    outside[rect.slices()] = False
    assert (comp._buffer.array[outside] == 0xDEADBEEF).all()

    # Not vacuous: the band size actually split the rect as intended, and a
    # rect of at most SINGLE_CALL_BANDS bands went in one call.
    if rect.area <= module.SINGLE_CALL_BANDS * band_pixels:
        assert len(bands) == 1
    else:
        rows = max(1, band_pixels // rect.w)
        assert len(bands) == -(-rect.h // rows) > 1


def _one_call_composite(doc: Document) -> np.ndarray:
    out = np.zeros((doc.size.h, doc.size.w), dtype=np.uint32)
    composite_rgba(doc.layers, doc.size, out)
    return out


def test_a_small_rect_after_a_full_one_reuses_the_index_buffer():
    """The index buffer is canvas-sized, so an alternation of full-canvas
    and stroke-sized rects never reallocates it. Indexed: the RGBA path
    keeps float32 planes of its own and has no index buffer."""
    doc = make_indexed_doc(BAND_SIZE, layers=3)
    comp = DocumentCompositor(doc)
    comp.composite()
    scratch = comp._indices
    for rect in (Rect(1, 1, 2, 2), doc.rect, Rect(0, 5, 11, 1)):
        comp.invalidate(rect)
        comp.composite()
        assert comp._indices is scratch


# ----------------------------------------------------------------------
# The band pool: a banded RGBA recomposite runs its bands on threads
# ----------------------------------------------------------------------


@pytest.fixture
def band_workers(monkeypatch):
    """Set the band pool's worker count for this test, whatever the CPU
    affinity, so a 1-core runner cannot quietly run every case serial."""
    from daubed.render import band_pool

    return lambda n: monkeypatch.setattr(band_pool, "workers", lambda: n)


def _pool_doc(dense: bool) -> Document:
    """SPLIT_SIZE, five layers over an opaque bottom, mixed blend modes and
    opacities. Sparse leaves most of every layer above the bottom blank, so
    some bands have no contributor but the bottom."""
    rng = np.random.default_rng(57 if dense else 58)
    h, w = SPLIT_SIZE.h, SPLIT_SIZE.w
    modes = [BlendMode.NORMAL, BlendMode.MULTIPLY, BlendMode.SCREEN, BlendMode.OVERLAY]
    layers = []
    for index in range(5):
        px = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        if index == 0:
            px[:, :, 3] = 255
        elif not dense:
            px[:, :, 3] = 0
            top = int(rng.integers(0, h - 6))
            px[top : top + 6, 5:30, 3] = rng.integers(1, 256, size=(6, 25))
        layers.append(Layer(pixels=px, name=f"L{index}"))
    for layer, mode in zip(layers[1:], modes):
        layer.blend_mode = mode
    layers[2].opacity = 0.6
    return Document(size=SPLIT_SIZE, kind=PixelKind.RGBA8, layers=layers)


def _tie_doc() -> Document:
    """Alpha 17 under alpha 195 at opacity 0.25, both Normal: coverage is
    exactly 62.5/255 everywhere, so every pixel goes through the tie replay."""
    rng = np.random.default_rng(59)
    h, w = SPLIT_SIZE.h, SPLIT_SIZE.w
    layers = []
    for alpha in (17, 195):
        px = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        px[:, :, 3] = alpha
        layers.append(Layer(pixels=px, name=f"A{alpha}"))
    doc = Document(size=SPLIT_SIZE, kind=PixelKind.RGBA8, layers=layers)
    doc.active_index = 1
    return doc


def _composited(doc: Document) -> np.ndarray:
    comp = DocumentCompositor(doc)
    comp._buffer.array[:] = 0xDEADBEEF
    comp.composite()
    return comp._buffer.array.copy()


@pytest.fixture
def ties(monkeypatch):
    """How many bands `finalise` replays at an alpha tie."""
    from daubed.render import fast_rgba

    calls = []
    real = fast_rgba._alpha_near_ties

    def counting(*args):
        calls.append(1)
        real(*args)

    monkeypatch.setattr(fast_rgba, "_alpha_near_ties", counting)
    return calls


# Control: reverted by shifting the pooled band's origin down one row in
# `_composite_rect`; the output then disagrees with one unbanded call, red.
@pytest.mark.parametrize("workers", [2, 4])
@pytest.mark.parametrize("fixture", ["dense", "sparse", "ties"])
def test_threaded_bands_equal_serial_bands_byte_for_byte(
    small_bands, band_workers, ties, fixture, workers
):
    if fixture == "ties":
        doc = _tie_doc()
        doc.layers[1].opacity = 0.25
    else:
        doc = _pool_doc(fixture == "dense")
    band_workers(1)
    serial = _composited(doc)
    band_workers(workers)
    threaded = _composited(doc)

    np.testing.assert_array_equal(threaded, serial)
    np.testing.assert_array_equal(threaded, _one_call_composite(doc))
    if fixture == "ties":
        assert len(ties) == 2 * small_bands + 1
    else:
        assert_display_matches(threaded, doc)


def _split_ticks(doc: Document) -> tuple[np.ndarray, np.ndarray]:
    """The split cache's build tick and the tick after it, on the active layer."""
    split = doc.active_index
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.5, index=split)
    comp.composite()
    build = comp._buffer.array.copy()
    assert comp.split_cache_nbytes > 0
    _field(comp, doc, "opacity", 0.25, index=split)
    comp.composite()
    _assert_display_and_alpha(comp, doc)
    return build, comp._buffer.array.copy()


# Control: reverted by storing each band's planes at `(number + 1) % n`; the
# ticks then composite another band's backdrop, red.
@pytest.mark.parametrize("workers", [2, 4])
@pytest.mark.parametrize("fixture", ["normal", "mixed", "ties"])
def test_threaded_split_ticks_equal_serial_byte_for_byte(
    small_bands, band_workers, ties, fixture, workers
):
    def make():
        if fixture == "ties":
            return _tie_doc()
        above = [BlendMode.NORMAL] * 2
        if fixture == "mixed":
            above = [BlendMode.MULTIPLY, BlendMode.NORMAL, BlendMode.SCREEN]
        return _split_doc(above)

    band_workers(1)
    serial = _split_ticks(make())
    serial_ties = len(ties)
    band_workers(workers)
    threaded = _split_ticks(make())

    np.testing.assert_array_equal(threaded[0], serial[0])
    np.testing.assert_array_equal(threaded[1], serial[1])
    if fixture == "ties":
        # The 0.25 tick ties everywhere, on both runs.
        assert serial_ties >= small_bands
        assert len(ties) - serial_ties == serial_ties


def _two_party(monkeypatch, name: str) -> set[int]:
    """Wrap compositor's `name` so each call records its thread and waits for
    a second call: a band cannot finish until another band is running beside
    it, so one thread draining the queue alone times out instead. Needs an
    even number of calls, or the last one waits alone."""
    import threading

    from daubed.render import compositor as module

    barrier = threading.Barrier(2, timeout=5)
    idents = set()
    real = getattr(module, name)

    def waiting(*args, **kwargs):
        idents.add(threading.get_ident())
        barrier.wait()
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, waiting)
    return idents


# Control: reverted by `band_workers(1)`; the barrier then times out, red.
def test_a_banded_composite_really_runs_on_two_threads(small_bands, band_workers, monkeypatch):
    assert small_bands % 2 == 0
    band_workers(2)
    idents = _two_party(monkeypatch, "composite_rgba")
    doc = _pool_doc(dense=True)
    np.testing.assert_array_equal(_composited(doc), _one_call_composite(doc))
    assert len(idents) == 2


# Control: as above.
def test_a_split_tick_really_runs_on_two_threads(small_bands, band_workers, monkeypatch):
    assert small_bands % 2 == 0
    band_workers(2)
    doc = _split_doc([BlendMode.NORMAL] * 2)
    comp = DocumentCompositor(doc)
    comp.composite()
    _field(comp, doc, "opacity", 0.8, index=2)
    comp.composite()
    idents = _two_party(monkeypatch, "finalise")
    _field(comp, doc, "opacity", 0.6, index=2)
    comp.composite()
    assert len(idents) == 2
    _assert_display_and_alpha(comp, doc)


# Control: reverted by dropping `run_bands`' re-raise, red.
def test_an_exception_in_a_band_reaches_the_caller(small_bands, monkeypatch):
    from daubed.render import compositor as module

    real = module.composite_rgba

    def failing(layers, size, out, band, scratch, **kwargs):
        if band.y == 8:
            raise RuntimeError("band failed")
        real(layers, size, out, band, scratch, **kwargs)

    monkeypatch.setattr(module, "composite_rgba", failing)
    with pytest.raises(RuntimeError, match="band failed"):
        DocumentCompositor(_pool_doc(dense=True)).composite()


# ----------------------------------------------------------------------
# The index buffer: what a display-time palette view regathers
# ----------------------------------------------------------------------


def _t5_doc(size: Size = SIZE, layers: int = 2) -> Document:
    """Transparent at 5, not 0, so a blank or unwritten buffer is wrong."""
    doc = make_indexed_doc(size, layers)
    doc.palette = make_palette(transparent=(5,))
    for layer in doc.layers[1:]:
        # Holes in the upper layers, so the stack really flattens.
        layer.pixels[::2, ::3] = 5
    return doc


def test_the_indices_match_save_flatten_after_the_first_composite():
    doc = _t5_doc()
    comp = DocumentCompositor(doc)
    assert comp.indices is None, "nothing composited yet"
    comp.composite()
    np.testing.assert_array_equal(comp.indices, save_flatten(doc))


def test_the_indices_are_read_only():
    doc = _t5_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    with pytest.raises(ValueError):
        comp.indices[0, 0] = 1


def test_the_indices_follow_a_narrow_acknowledged_stroke():
    """The narrow path writes the index buffer too, not only the pixels. The
    dab changes the flattened index at its pixel, and everything else is
    poisoned first, so a narrow write is what the rest proves."""
    doc = _t5_doc(layers=1)
    doc.layers[0].pixels[3, 4] = 2
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._indices[:] = 77

    _dab(comp, doc, at=(4, 3), value=3)
    comp.composite()

    assert comp.indices[3, 4] == 3 == save_flatten(doc)[3, 4]
    untouched = np.ones((SIZE.h, SIZE.w), dtype=bool)
    untouched[3, 4] = False
    assert (comp.indices[untouched] == 77).all(), "the rect stayed narrow"


def test_the_indices_match_save_flatten_after_a_stale_fingerprint_full_one():
    doc = _t5_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._indices[:] = 77
    doc.layers[0].pixels[0, :] = 4
    doc.layers[0].touch()
    comp.composite()
    np.testing.assert_array_equal(comp.indices, save_flatten(doc))


def test_the_indices_match_save_flatten_when_banded(monkeypatch):
    from daubed.render import compositor as module

    monkeypatch.setattr(module, "BAND_PIXELS", 17)
    doc = _t5_doc(BAND_SIZE, layers=3)
    comp = DocumentCompositor(doc)
    comp.composite()
    np.testing.assert_array_equal(comp.indices, save_flatten(doc))


def test_a_truecolour_document_has_no_indices():
    comp = DocumentCompositor(make_rgba_doc())
    comp.composite()
    assert comp.indices is None


def test_the_index_buffer_follows_a_resize():
    doc = _t5_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    bigger = Size(SIZE.w + 3, SIZE.h + 2)
    doc.size = bigger
    rng = np.random.default_rng(99)
    doc.layers = [
        Layer(pixels=rng.integers(0, 8, size=(bigger.h, bigger.w), dtype=np.uint8))
    ]
    comp.composite()
    assert comp.indices.shape == (bigger.h, bigger.w)
    np.testing.assert_array_equal(comp.indices, save_flatten(doc))


def test_the_serial_moves_on_a_plain_invalidate_the_fingerprint_does_not_see():
    """What a display cache keyed on the fingerprint would miss: a rect
    recomposited with no revision moved."""
    doc = _t5_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    serial, fingerprint = comp.serial, comp.fingerprint

    comp.composite()
    assert comp.serial == serial, "nothing dirty, nothing written"

    comp.invalidate(Rect(1, 1, 2, 2))
    comp.composite()
    assert comp.fingerprint == fingerprint
    assert comp.serial != serial


# ----------------------------------------------------------------------
# The dirty region: several rects, merged by cost
#
# Each control named below was run: the change it describes was made to
# `render/compositor.py` and the test watched going red. Stale pixels are the
# failure that matters here, and it is silent, so the randomised test's
# control (a rect the composite never reaches) is the one to keep working.
# ----------------------------------------------------------------------

REGION_SIZE = Size(256, 256)
#: Far apart: their bounding box wastes about 58,000 pixels, well past the
#: merge slack.
FAR_A = Rect(4, 6, 20, 18)
FAR_B = Rect(230, 228, 20, 18)

REGION_DOCS = {
    "rgba": lambda: make_rgba_doc(REGION_SIZE, 2),
    "indexed": lambda: _t5_doc(REGION_SIZE, 2),
}


# Control: `_mark_dirty` merging whatever the waste (`or True` on its slack
# test) records the one bounding box, red.
@pytest.mark.parametrize("kind", sorted(REGION_DOCS))
def test_two_far_apart_invalidates_composite_as_two_rects(kind):
    comp = DocumentCompositor(REGION_DOCS[kind]())
    comp.composite()
    rects = _recording(comp)

    comp.invalidate(FAR_A)
    comp.invalidate(FAR_B)
    comp.composite()

    assert rects == [FAR_A, FAR_B]


# Control: the same always-merge change redraws the gap as well, red.
@pytest.mark.parametrize("kind", sorted(REGION_DOCS))
def test_two_far_apart_rects_are_redrawn_and_nothing_between_them_is(kind):
    """Seeded with a sentinel, so 'left alone' is distinguishable from
    'redrawn to the same pixels'. The index buffer is poisoned the same way."""
    doc = REGION_DOCS[kind]()
    comp = DocumentCompositor(doc)
    comp.composite()
    expected = comp._buffer.array.copy()
    comp._buffer.array[:] = 0xDEADBEEF
    if comp._indices is not None:
        comp._indices[:] = 77

    comp.invalidate(FAR_A)
    comp.invalidate(FAR_B)
    comp.composite()

    between = np.ones((REGION_SIZE.h, REGION_SIZE.w), dtype=bool)
    for rect in (FAR_A, FAR_B):
        between[rect.slices()] = False
        np.testing.assert_array_equal(
            comp._buffer.array[rect.slices()], expected[rect.slices()]
        )
    assert (comp._buffer.array[between] == 0xDEADBEEF).all()
    if comp.indices is not None:
        flat = save_flatten(doc)
        np.testing.assert_array_equal(comp.indices[~between], flat[~between])
        assert (comp.indices[between] == 77).all()


#: Rect sequences that must end as one pending rect. The two bridged ones
#: start with a pair too far apart to merge; the third rect merges with one
#: of them and only the merged result reaches the other.
MERGING = {
    "overlapping": [Rect(10, 10, 40, 40), Rect(30, 30, 40, 40)],
    "contained": [Rect(10, 10, 100, 100), Rect(40, 40, 10, 10)],
    "containing": [Rect(40, 40, 10, 10), Rect(10, 10, 100, 100)],
    "near_adjacent": [Rect(10, 10, 20, 20), Rect(34, 10, 20, 20)],
    "bridged": [Rect(0, 0, 60, 100), Rect(120, 0, 60, 100), Rect(50, 0, 80, 100)],
    "bridged_back": [
        Rect(0, 0, 60, 100),
        Rect(120, 0, 60, 100),
        Rect(90, 0, 30, 10),
    ],
}


# Control: `_mark_dirty` stopping after its first merge instead of retrying
# leaves both bridged cases as two rects, red.
@pytest.mark.parametrize("name", sorted(MERGING))
def test_rects_cheaper_composited_together_merge_into_one(name):
    comp = DocumentCompositor(make_rgba_doc(REGION_SIZE, 2))
    comp.composite()
    rects = _recording(comp)
    sequence = MERGING[name]

    union = sequence[0]
    for count, rect in enumerate(sequence, 1):
        comp.invalidate(rect)
        union = union.union(rect)
        if name.startswith("bridged") and count == 2:
            assert len(comp.dirty_rects) == 2, "the pair must start out apart"
    assert comp.dirty_rects == (union,)
    comp.composite()

    assert rects == [union]


def _scattered(count: int) -> list[Rect]:
    """`count` 8x8 rects, every pair at least 80 pixels apart on both axes,
    so no two are within the merge slack of each other."""
    rows = [(i * 5) % count for i in range(count)]
    assert len(set(rows)) == count, "the rows must be a permutation"
    return [Rect(8 + 80 * i, 8 + 80 * row, 8, 8) for i, row in enumerate(rows)]


# Control: `_mark_dirty` returning before its cap check composites every
# rect separately, red.
def test_more_far_apart_rects_than_the_cap_composite_as_at_most_the_cap():
    from daubed.render.compositor import MAX_DIRTY_RECTS

    doc = _block_doc()
    comp = DocumentCompositor(doc)
    comp.composite()
    expected = comp._buffer.array.copy()
    comp._buffer.array[:] = 0xDEADBEEF
    rects = _recording(comp)
    scattered = _scattered(MAX_DIRTY_RECTS + 4)
    assert scattered[-1].intersect(doc.rect) == scattered[-1]

    for rect in scattered[:MAX_DIRTY_RECTS]:
        comp.invalidate(rect)
    assert comp.dirty_rects == tuple(scattered[:MAX_DIRTY_RECTS]), "all far apart"
    for rect in scattered[MAX_DIRTY_RECTS:]:
        comp.invalidate(rect)
    comp.composite()

    assert 1 < len(rects) <= MAX_DIRTY_RECTS
    for rect in scattered:
        assert any(rect.intersect(done) == rect for done in rects), rect
        np.testing.assert_array_equal(
            comp._buffer.array[rect.slices()], expected[rect.slices()]
        )


# Control: taking the pair that wastes most (`max` for `min`) merges two
# others, red.
def test_past_the_cap_the_pair_that_wastes_least_is_the_one_merged():
    from daubed.render.compositor import MAX_DIRTY_RECTS

    comp = DocumentCompositor(_block_doc())
    comp.composite()
    diagonal = [Rect(100 * i, 100 * i, 8, 8) for i in range(MAX_DIRTY_RECTS)]
    # 70 pixels on from the last: too far to merge by slack, nearer than any
    # other pair.
    extra = diagonal[-1].translated(70, 70)

    for rect in diagonal + [extra]:
        comp.invalidate(rect)

    assert comp.dirty_rects == (*diagonal[:-1], diagonal[-1].union(extra))


REGION_CASES = {
    "indexed": None,
    "normal": BlendMode.NORMAL,
    "multiply": BlendMode.MULTIPLY,
    "screen": BlendMode.SCREEN,
    "soft_light": BlendMode.SOFT_LIGHT,
    "difference": BlendMode.DIFFERENCE,
}


def _region_doc(case: str) -> Document:
    """Three layers. Indexed: transparent at 5 with holes in the upper two.
    Truecolour: the upper two in the case's blend mode, the top at 60%."""
    if case == "indexed":
        return _t5_doc(REGION_SIZE, layers=3)
    doc = make_rgba_doc(REGION_SIZE, layers=3)
    doc.set_layer_field(1, "blend_mode", REGION_CASES[case])
    doc.set_layer_field(2, "blend_mode", REGION_CASES[case])
    doc.set_layer_field(2, "opacity", 0.6)
    return doc


# Control: `composite()` skipping the last of several rects (`dirty[:-1]`
# in its loop) leaves that rect's edit off screen, red in every case.
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("case", sorted(REGION_CASES))
def test_random_rect_sequences_leave_no_stale_pixel(case, seed):
    """Rounds of acknowledged edits at random rects on random layers, up to
    more per round than the cap, each round ending in one composite. The
    buffer must equal a fresh compositor's after every round, and a
    truecolour one must also sit within the display tolerance of the
    reference."""
    doc = _region_doc(case)
    indexed = doc.kind is PixelKind.INDEX8
    comp = DocumentCompositor(doc)
    comp.composite()
    rects = _recording(comp)
    rng = np.random.default_rng(1000 + seed)
    rounds_with_several = 0
    for _round in range(6):
        for _edit in range(int(rng.integers(1, 13))):
            layer = doc.layers[int(rng.integers(len(doc.layers)))]
            w, h = (int(v) for v in rng.integers(1, 40, size=2))
            rect = Rect(
                int(rng.integers(0, REGION_SIZE.w - w)),
                int(rng.integers(0, REGION_SIZE.h - h)),
                w,
                h,
            )
            shape = layer.pixels[rect.slices()].shape
            high = len(doc.palette) if indexed else 256
            layer.pixels[rect.slices()] = rng.integers(0, high, size=shape)
            layer.touch()
            comp.invalidate(rect, accounts_for=layer)
        rounds_with_several += len(comp.dirty_rects) > 1
        comp.composite()

        fresh = DocumentCompositor(doc)
        fresh.composite()
        np.testing.assert_array_equal(comp._buffer.array, fresh._buffer.array)
        if indexed:
            np.testing.assert_array_equal(comp.indices, save_flatten(doc))
        else:
            assert_display_matches(comp._buffer.array, doc)
    assert doc.rect not in rects, "a full recomposite would hide a skipped rect"
    assert rounds_with_several >= 3, "too few rounds left several rects pending"


def test_dirty_rect_is_the_bounding_box_and_dirty_rects_the_list():
    doc = make_rgba_doc(REGION_SIZE, 2)
    comp = DocumentCompositor(doc)
    assert comp.dirty_rects == (doc.rect,), "a new compositor starts fully dirty"
    comp.composite()
    assert comp.dirty_rect is None
    assert comp.dirty_rects == ()

    comp.invalidate(FAR_A)
    comp.invalidate(FAR_B)
    assert comp.dirty_rects == (FAR_A, FAR_B)
    assert comp.dirty_rect == FAR_A.union(FAR_B)

    comp.composite()
    assert comp.dirty_rect is None
    assert comp.dirty_rects == ()


@pytest.mark.parametrize("kind", sorted(REGION_DOCS))
def test_an_unacknowledged_change_collapses_several_rects_to_the_whole_document(kind):
    """The safety net is not weakened by the region being a list: a change
    nobody acknowledged, far from both pending rects, still reaches the
    screen through a full recomposite."""
    doc = REGION_DOCS[kind]()
    comp = DocumentCompositor(doc)
    comp.composite()
    comp._buffer.array[:] = 0xDEADBEEF
    rects = _recording(comp)

    layer = doc.layers[-1]
    layer.pixels[120:130, 120:130] = 3
    layer.touch()  # deliberately not acknowledged
    comp.invalidate(FAR_A)
    comp.invalidate(FAR_B)
    assert len(comp.dirty_rects) == 2
    comp.composite()

    assert rects == [doc.rect]
    assert comp.dirty_rects == ()
    np.testing.assert_array_equal(comp._buffer.array, _fresh(doc))


# ----------------------------------------------------------------------
# The hard cases (tests/hard_cases.py), whole files end to end
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", hard_cases.names())
def test_hard_cases_composite_to_the_lut_expansion_of_save_flatten(name):
    """The generated hard-case set: 4-bit, two transparent indices, a
    partial-alpha ramp, negative grAb offsets, one file large enough to
    composite in bands.

    This asserts that the pixels on screen are exactly `save_flatten`'s output
    expanded through the palette, with no second opinion anywhere in the
    display path.
    """
    from daubed.io import png_doc

    doc = png_doc.load(hard_cases.path(name))
    comp = DocumentCompositor(doc)
    comp.composite()

    flat = save_flatten(doc)
    if doc.kind is PixelKind.INDEX8:
        expected = doc.palette.lut_premul[flat]
    else:
        expected = pack_premultiplied(flat)
    np.testing.assert_array_equal(comp._buffer.array, expected)


def test_the_hard_case_set_is_actually_present():
    """A parametrize over an empty list is a silently-passing test file. This
    is the guard that the hard cases really ran."""
    assert len(hard_cases.names()) >= hard_cases.MIN_FILES


def test_one_hard_case_takes_the_banded_composite_path():
    """The large hard case is there to reach the band-by-band recomposite,
    which a rect of at most `SINGLE_CALL_BANDS` bands never takes. Pinned
    against the constants, so raising them cannot quietly retire the case."""
    from daubed.io import png_doc
    from daubed.render.compositor import BAND_PIXELS, SINGLE_CALL_BANDS

    areas = [png_doc.load(p).rect.area for p in hard_cases.paths()]
    assert max(areas) > SINGLE_CALL_BANDS * BAND_PIXELS


def test_offsets_survive_loading_a_hard_case():
    """Negative grAb offsets live in this set; they are display-relevant, since
    the canvas draws the sprite-offset crosshair, so loading must not quietly drop them."""
    from daubed.io import png_doc

    docs = [png_doc.load(p) for p in hard_cases.paths()]
    assert any(
        isinstance(doc.offsets, Point) and min(doc.offsets.x, doc.offsets.y) < 0
        for doc in docs
    )
