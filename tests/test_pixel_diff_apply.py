"""`PixelDiffItem.apply` against the byte-wise reference it replaced.

The shipped apply moves rgba8 pixels as `uint32` words and picks between a
boolean and a flat-offset swap by how fragmented the mask is. Neither shortcut
may change a single byte, so every case here applies the item and the
reference forward then back on identical copies and compares everything.

**The reference is kept permanently**, the same arrangement as the
compositor's. Backgrounds are random rather than uniform on purpose: over a
uniform background a `stored` written in reverse order is identical to the
right one, and a reordering bug would pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import pixel_diff
from daubed.core.history import scratch as scratch_module
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import pack_mask
from daubed.tools.base import ToolContext
from daubed.tools.brush import BrushTool

W, H = 400, 240
TRANSPARENT_INDEX = 5
#: Odd width, so each packed row carries three padding bits.
ODD = Rect(7, 5, 301, 150)


def reference_apply(item: PixelDiffItem, document: Document, *, forward: bool) -> None:
    """The apply this module guards, as it was: 3-D boolean indexing on bytes.

    Validation is not repeated; the shipped apply's refusals have their own
    tests in `test_history.py`.
    """
    target = document.layers[document.layer_index_by_uid(item.layer_uid)]
    bounds = item.bounds
    mask = (
        None
        if item.packed is None
        else np.unpackbits(item.packed, axis=1, count=bounds.w).astype(bool)
    )
    count = bounds.area if mask is None else int(mask.sum())
    expected = (count,) if target.kind is PixelKind.INDEX8 else (count, 4)
    window = target.pixels[bounds.slices()]
    if mask is None:
        current = window.reshape(expected).copy()
        window[...] = item.stored.reshape(window.shape)
    else:
        current = window[mask].copy()
        window[mask] = item.stored
    item.stored = current
    item._last_forward = forward
    target.touch()


def _palette() -> Palette:
    entries = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        entries[i] = (i * 17 % 256, 255 - i * 11 % 256, i * 5 % 256, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=256)


def _doc(kind: PixelKind, pixels: np.ndarray) -> Document:
    extra = {"palette": _palette()} if kind is PixelKind.INDEX8 else {}
    return Document(size=Size(W, H), kind=kind, layers=[Layer(pixels=pixels)], **extra)


def _background(kind: PixelKind, seed: int) -> np.ndarray:
    shape = (H, W) if kind is PixelKind.INDEX8 else (H, W, 4)
    return np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)


def _stroke(kind: PixelKind):
    """A real brush stroke, recorded through BrushTool and the history.

    The tile scratch, the only tier that records a diff, is forced on: a layer
    this small would otherwise take the snapshot tier.
    """
    doc = _doc(kind, _background(kind, 11))
    ctx = ToolContext(document=doc, palette_index=7, primary_color=(12, 200, 90, 255))
    tool = BrushTool()
    tool.set_option("size", 13)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(scratch_module, "CLONE_THRESHOLD_BYTES", 0)
        tool.on_press(ctx, 20, 30)
        tool.on_move(ctx, 380, 90)
        tool.on_release(ctx, 380, 90)
    item = doc.history.undo_items()[-1]
    assert isinstance(item, PixelDiffItem), type(item).__name__
    return doc.layers[0].pixels, item


def _hand(kind: PixelKind, bounds: Rect, mask: np.ndarray | None, seed: int, *, pad=False):
    """A hand-built item: random `stored` over `mask`, optionally with every
    padding bit past `bounds.w` set, which both applies must ignore."""
    rng = np.random.default_rng(seed)
    count = bounds.area if mask is None else int(np.count_nonzero(mask))
    shape = (count,) if kind is PixelKind.INDEX8 else (count, 4)
    packed = None if mask is None else pack_mask(mask)
    if pad:
        bits = (-bounds.w) % 8
        assert bits, "pad needs a width that is not a multiple of 8"
        packed[:, -1] |= np.uint8((1 << bits) - 1)
    stored = rng.integers(0, 256, size=shape, dtype=np.uint8)
    item = PixelDiffItem(layer_uid=-1, bounds=bounds, packed=packed, stored=stored)
    return _background(kind, seed + 100), item


def _random_mask(share: float, seed: int, bounds: Rect = ODD) -> np.ndarray:
    return np.random.default_rng(seed).random((bounds.h, bounds.w)) < share


def _near_full(bounds: Rect) -> np.ndarray:
    mask = np.ones((bounds.h, bounds.w), dtype=bool)
    mask[::17, ::13] = False
    return mask


RGBA, IDX = PixelKind.RGBA8, PixelKind.INDEX8

#: name -> (kind, builder, whether the flat-offset swap should be the one picked)
CASES = {
    "rgba8 stroke": (RGBA, lambda: _stroke(RGBA), False),
    "rgba8 near-full": (RGBA, lambda: _hand(RGBA, ODD, _near_full(ODD), 1), False),
    "rgba8 packed=None": (RGBA, lambda: _hand(RGBA, ODD, None, 2), None),
    "rgba8 random 50% pad bits set": (
        RGBA,
        lambda: _hand(RGBA, ODD, _random_mask(0.5, 3), 4, pad=True),
        True,
    ),
    "rgba8 random 3%": (RGBA, lambda: _hand(RGBA, ODD, _random_mask(0.03, 5), 6), True),
    "rgba8 empty mask": (
        RGBA,
        lambda: _hand(RGBA, ODD, np.zeros((ODD.h, ODD.w), dtype=bool), 7),
        False,
    ),
    "index8 stroke, transparent 5": (IDX, lambda: _stroke(IDX), False),
    "index8 packed=None": (IDX, lambda: _hand(IDX, ODD, None, 8), None),
    "index8 random 50% pad bits set": (
        IDX,
        lambda: _hand(IDX, ODD, _random_mask(0.5, 9), 10, pad=True),
        True,
    ),
}


def _side(kind, source, template, *, order="C", stored=None):
    pixels = np.asarray(source.copy(), order=order)
    doc = _doc(kind, pixels)
    item = PixelDiffItem(
        layer_uid=doc.layers[0].uid,
        bounds=template.bounds,
        packed=None if template.packed is None else template.packed.copy(),
        stored=template.stored.copy() if stored is None else stored,
        description=template.description,
    )
    return doc, item


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def _oracle(kind, source, template, **side_kw) -> list[str]:
    """Forward, back, and the round trip; every mismatch as a line of text."""
    failures = []
    ref_doc, ref_item = _side(kind, source, template)
    doc, item = _side(kind, source, template, **side_kw)
    pixels = doc.layers[0].pixels
    for step, forward in (("forward", True), ("back", False)):
        revision = doc.layers[0].revision
        reference_apply(ref_item, ref_doc, forward=forward)
        item.apply(doc, forward=forward)
        if doc.layers[0].pixels is not pixels:
            failures.append(f"{step}: the layer's pixel array was replaced")
        if not _same(doc.layers[0].pixels, ref_doc.layers[0].pixels):
            failures.append(f"{step}: layer pixels differ")
        if not _same(item.stored, ref_item.stored):
            failures.append(f"{step}: stored differs")
        if doc.layers[0].revision != revision + 1:
            failures.append(f"{step}: layer not touched exactly once")
        if item._last_forward is not forward:
            failures.append(f"{step}: direction not recorded")
    if not _same(np.ascontiguousarray(doc.layers[0].pixels), source):
        failures.append("round trip: layer pixels not restored")
    if not _same(item.stored, template.stored):
        failures.append("round trip: stored not restored")
    return failures


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    kind, build, flat = CASES[request.param]
    source, template = build()
    return kind, source, template, flat


def test_apply_matches_the_reference_byte_for_byte(case):
    kind, source, template, _flat = case
    assert _oracle(kind, source, template) == []


def test_each_case_takes_the_swap_it_was_written_for(case):
    """Otherwise a fixture meant for the flat-offset swap could quietly stop
    reaching it, and the positive controls below would test nothing."""
    _kind, _source, template, flat = case
    if flat is None:
        assert template.packed is None
    else:
        assert pixel_diff._fragmented(template.packed) is flat


def test_a_layer_that_cannot_take_the_shortcuts_still_matches(case):
    """Fortran order: no uint32 view on rgba8, and no flat offsets on either
    kind, since reshaping its row band would copy and the write would be lost."""
    kind, source, template, _flat = case
    assert _oracle(kind, source, template, order="F") == []


def test_a_non_contiguous_stored_is_accepted(case):
    kind, source, template, _flat = case
    stored = np.asfortranarray(template.stored)
    if stored.ndim == 2 and stored.shape[0] > 1:
        assert not stored.flags.c_contiguous
    assert _oracle(kind, source, template, stored=stored) == []


# ----------------------------------------------------------------------
# Positive controls: each break must turn the oracle red on these fixtures.
# ----------------------------------------------------------------------


def _scatter_first_bool(window, mask, stored):
    if mask is None:
        window[...] = stored.reshape(window.shape)
        return window.copy()
    window[mask] = stored
    return window[mask]


def _reversed_bool(window, mask, stored):
    if mask is None:
        current = window.copy()
        window[...] = stored[::-1].reshape(window.shape)
        return current
    current = window[mask]
    window[mask] = stored[::-1]
    return current


def _scatter_first_index(live, bounds, mask, stored):
    wide = np.zeros((bounds.h, live.shape[1]), dtype=np.bool_)
    wide[:, bounds.x : bounds.right] = mask
    flat = live[bounds.y : bounds.bottom].reshape(-1)
    at = np.flatnonzero(wide)
    flat[at] = stored
    return flat.take(at)


def _reversed_index(live, bounds, mask, stored):
    wide = np.zeros((bounds.h, live.shape[1]), dtype=np.bool_)
    wide[:, bounds.x : bounds.right] = mask
    flat = live[bounds.y : bounds.bottom].reshape(-1)
    at = np.flatnonzero(wide)
    current = flat.take(at)
    flat[at] = stored[::-1]
    return current


def _off_by_one_index(live, bounds, mask, stored):
    wide = np.zeros((bounds.h, live.shape[1]), dtype=np.bool_)
    wide[:, bounds.x : bounds.right] = mask
    flat = live[bounds.y : bounds.bottom].reshape(-1)
    at = np.flatnonzero(wide) + 1
    current = flat.take(at)
    flat[at] = stored
    return current


@pytest.mark.parametrize(
    "name, attr, broken",
    [
        ("rgba8 stroke", "_swap_bool", _scatter_first_bool),
        ("rgba8 stroke", "_swap_bool", _reversed_bool),
        ("rgba8 packed=None", "_swap_bool", _scatter_first_bool),
        ("index8 stroke, transparent 5", "_swap_bool", _reversed_bool),
        ("rgba8 random 50% pad bits set", "_swap_index", _scatter_first_index),
        ("rgba8 random 50% pad bits set", "_swap_index", _reversed_index),
        ("rgba8 random 50% pad bits set", "_swap_index", _off_by_one_index),
        ("index8 random 50% pad bits set", "_swap_index", _off_by_one_index),
    ],
)
def test_a_broken_swap_is_caught(monkeypatch, name, attr, broken):
    kind, build, _flat = CASES[name]
    source, template = build()
    monkeypatch.setattr(pixel_diff, attr, broken)
    assert _oracle(kind, source, template) != []
