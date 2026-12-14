"""Smart Fill's output pinned against fills saved from an earlier build.

The other determinism tests compare the code against itself (chunking
invariance, a tie whose order does not matter, periodic textures any pick
order reconstructs), so none of them can see a changed front pick. These use a
non-periodic texture, where the order pixels are filled in decides what gets
copied, and compare against arrays saved before the fill gained its source and
order controls: the core's defaults and the operation's Whole layer source must
still give exactly that fill.

`python -m tests.test_smart_fill_goldens` rewrites the fixture. Only do that
for a deliberate change to the default fill, never to turn a failure green.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.inpaint import indexed_scoring, inpaint
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.ops.smart_fill import SmartFillOperation

GOLDENS = Path(__file__).parent / "fixtures" / "smart_fill_goldens.npz"
TRANSPARENT = 5
HOLE = Rect(14, 12, 12, 13)
VARIATIONS = (0, 30)
SEED = 7


def _palette() -> Palette:
    entries = np.array(
        [(25 * i, 255 - 20 * i, (70 * i) % 256, 255) for i in range(10)], dtype=np.uint8
    )
    entries[TRANSPARENT] = (90, 60, 30, 0)
    return Palette(entries=entries)


def _indices() -> np.ndarray:
    """Blocks of 2x2 drawn from a few indices, transparent among them: no
    period, so a fill copies whatever its pick order happens to reach."""
    rng = np.random.default_rng(2511)
    blocks = rng.choice(np.array([1, 3, TRANSPARENT, 8], dtype=np.uint8), size=(20, 20))
    return np.repeat(np.repeat(blocks, 2, axis=0), 2, axis=1)


def _rgba() -> np.ndarray:
    return indexed_scoring(_indices(), _palette()).copy()


def _hole() -> np.ndarray:
    hole = np.zeros((40, 40), dtype=bool)
    hole[HOLE.slices()] = True
    return hole


def _core_fill(kind: str, variation: int) -> np.ndarray:
    hole = _hole()
    if kind == "indexed":
        work = _indices()[:, :, None].copy()
        scoring = indexed_scoring(work, _palette())
    else:
        work = _rgba()
        scoring = None
    inpaint(work, hole, ~hole, scoring=scoring, variation=variation, seed=SEED)
    return work


def _apply_fill(kind: str, variation: int) -> np.ndarray:
    if kind == "indexed":
        doc = Document(
            size=Size(40, 40),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=_indices(), name="L0")],
            palette=_palette(),
        )
    else:
        doc = Document(
            size=Size(40, 40), kind=PixelKind.RGBA8, layers=[Layer(pixels=_rgba(), name="L0")]
        )
    doc.selection = Selection.from_rect(HOLE)
    values = {"sample_from": "layer", "variation": variation, "seed": SEED}
    assert SmartFillOperation().apply(doc, values, NULL_PROGRESS)
    return doc.layers[0].pixels.copy()


CASES = [
    (layer, kind, variation)
    for layer in ("core", "apply")
    for kind in ("indexed", "rgba")
    for variation in VARIATIONS
]


def _key(layer: str, kind: str, variation: int) -> str:
    return f"{layer}_{kind}_v{variation}"


def _render(layer: str, kind: str, variation: int) -> np.ndarray:
    return (_core_fill if layer == "core" else _apply_fill)(kind, variation)


@pytest.mark.parametrize(("layer", "kind", "variation"), CASES)
def test_the_default_fill_matches_the_saved_one(layer, kind, variation):
    with np.load(GOLDENS) as saved:
        expected = saved[_key(layer, kind, variation)]
    np.testing.assert_array_equal(_render(layer, kind, variation), expected)


def test_the_fixture_is_one_pick_order_can_change():
    """A fixture any order reconstructs could not catch a changed order."""
    with np.load(GOLDENS) as saved:
        filled = saved[_key("core", "rgba", 0)]
    assert not np.array_equal(filled, _rgba())
    assert len({filled[y, x].tobytes() for y, x in zip(*np.nonzero(_hole()))}) > 1


if __name__ == "__main__":
    np.savez_compressed(GOLDENS, **{_key(*case): _render(*case) for case in CASES})
    print(f"wrote {GOLDENS}")
