"""Colour to Transparency: make every pixel of one key colour transparent.

"Magic pink" keying is how a great deal of legacy game art carries its
transparency: a BMP, PCX or TGA sprite arrives with a flat key colour where
the holes should be. This turns that colour into real transparency.

**Truecolour: binary, never partial.** A pixel within tolerance of the key
has its alpha set to 0, and every other pixel is left exactly as it was, so
output alpha is always either 0 or the pixel's own original alpha. Krita's
Color to Alpha, the obvious prior art, is deliberately not the model: it
unmixes the key out of near-key pixels, writing partial alpha *and* altered
RGB, which is the job of Colour to Alpha, a separate truecolour command; this
one stays binary so it is safe on indexed art. The RGB under
a keyed pixel is left untouched (not zeroed, not set to the key), so this is
a pure alpha write, Set All Alpha to Max's reveal run in reverse.

**The match is per channel (Chebyshev) over RGB**: a pixel matches when
`max(|R-Rk|, |G-Gk|, |B-Bk|) <= limit`. Integer-exact, with no rounding at
the boundary, and the one a tooltip can state in a sentence. JPEG and
resample drift, the damage a tolerance exists to absorb, is per channel.
Alpha takes no part in the match: the key colour's own alpha component is
ignored, and a candidate pixel matches whatever its alpha.

**Tolerance is 0 to 100 %**, the same range and unit as the Fill's and the
wand's, mapped as `limit = round(tolerance * 255 / 100)` channel steps (half
up), so 0 % is exact equality and 100 % matches every pixel. That mapping
lives in `core/colour_match.py`, which both tools' tolerance reads too, so one
percentage means one thing across the program. Default 0, because genuine
magic pink is exact. A truecolour key writes alpha only, so like those two it
never has to choose an index from a colour.

**A feathered selection narrows by its half-covered shape**, not by blending
through its coverage. Blending alpha 0 into a pixel at partial coverage
would mint exactly the partial alpha this operation promises never to write.

**Indexed: exact, one palette index, no tolerance.** Comparing palette
colours by proximity is how a duplicate entry punches a hole through a
sprite: a Doom palette's transparent index (usually 247, which repeats the black at
index 0) can duplicate an opaque colour.
Which of two mechanisms runs is decided by the palette, not by an option:

- the key entry is already fully transparent: nothing to do;
- the palette already has a fully transparent index: every key pixel on the
  active layer is rewritten to the lowest one, narrowed by a selection, and
  the palette is untouched, so no second transparent index is minted (a
  `.lmp` or `.flat` holds at most one, and keyed sprites head for exactly
  those formats);
- the palette has no transparent entry: the key entry's own alpha goes to 0,
  which turns it transparent on every layer. Built through
  `Palette.with_entries`, which extends `trns_length` to cover it; carrying
  it verbatim, as the alpha-adjustment seam does, would lose the new alpha
  at save on the common fully opaque BMP or PCX palette.

The two indexed cases differ in reach (one layer against every layer), and
that is stated in the status tip rather than left to be discovered. Alpha
Threshold has the same palette-wide against active-layer split. The palette
case cannot be narrowed by a selection, so it refuses one; the pixel case is
an ordinary pixel edit a selection narrows, as Outline and Morphology are.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.colour_match import PERCENT_RANGE, tolerance_to_limit
from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.options import ColourOption, IndexOption, IntOption, OptionState
from daubed.ops.base import CATEGORY_ALPHA, MENU_ADJUSTMENTS, Availability, Operation

DESCRIPTION = "Colour to Transparency"

DEFAULT_KEY_COLOUR = (255, 0, 255, 255)
DEFAULT_KEY_INDEX = 0
DEFAULT_TOLERANCE = 0
TOLERANCE_RANGE = PERCENT_RANGE

#: Which indexed mechanism a palette selects. See the module docstring.
INDEXED_NOTHING = "nothing"
INDEXED_REWRITE = "rewrite"
INDEXED_PALETTE = "palette"

TOLERANCE_INDEXED_REASON = (
    "This document is indexed: the key is one exact palette index, since "
    "matching palette colours by closeness can punch holes through a sprite."
)
KEY_COLOUR_INDEXED_REASON = (
    "This document is indexed: the key is the palette-index option instead."
)
KEY_INDEX_TRUECOLOUR_REASON = (
    "This document is truecolour: the key is the RGB colour option instead."
)
SELECTION_WITHOUT_TRANSPARENT_INDEX_REASON = (
    "This palette has no transparent entry, so the key entry itself turns "
    "transparent on every layer; a selection cannot narrow that. Deselect first."
)


def key_mask(rgb: np.ndarray, key_rgb, limit: int) -> np.ndarray:
    """Which pixels of `rgb` (`(..., 3)` or `(..., 4)`) have every channel
    within `limit` of `key_rgb`. Signed arithmetic so `uint8` cannot wrap."""
    key = np.asarray(tuple(key_rgb)[:3], dtype=np.int16)
    difference = np.abs(rgb[..., :3].astype(np.int16) - key)
    return difference.max(axis=-1) <= limit


def indexed_case(palette, key: int) -> str:
    """Which indexed mechanism keying `key` runs on `palette`."""
    if palette.alphas[key] == 0:
        return INDEXED_NOTHING
    if palette.transparent_index is not None:
        return INDEXED_REWRITE
    return INDEXED_PALETTE


def _zero_alpha_at(alpha: np.ndarray, key: int) -> np.ndarray:
    """The palette alpha transform for the palette case: position is index."""
    out = np.array(alpha, dtype=np.uint8, copy=True)
    out[key] = 0
    return out


def _selected(selection, rect: Rect) -> np.ndarray | None:
    """The hard selection over `rect`, or None for all of it. A feathered one
    answers its half-covered shape, never None."""
    return None if selection is None else selection.window(rect)


def _keyed_truecolour(
    pixels, rect: Rect, selection, key_rgb, limit: int, step: int = 1
) -> np.ndarray:
    """`pixels` over `rect`, sampled every `step`, with the key's alpha zeroed,
    selection applied."""
    out = pixels[rect.slices()][::step, ::step].copy()
    hit = key_mask(out, key_rgb, limit)
    window = _selected(selection, rect)
    if window is not None:
        hit &= window[::step, ::step]
    out[:, :, 3][hit] = 0
    return out


def _keyed_indices(
    pixels, rect: Rect, selection, key: int, transparent: int, step: int = 1
) -> np.ndarray:
    """`pixels` (indices) over `rect`, sampled every `step`, with every `key`
    rewritten to `transparent`, selection applied."""
    out = pixels[rect.slices()][::step, ::step].copy()
    hit = out == key
    window = _selected(selection, rect)
    if window is not None:
        hit &= window[::step, ::step]
    out[hit] = transparent
    return out


class ColourKeyOperation(Operation):
    name = "colour_key"
    title = "Colour to Transparency..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_ALPHA
    icon = "adjust-colour-key"
    presets = True
    pointwise_window = True
    # Its pixel cases write the active layer; the palette case writes none.
    per_layer = True
    status_tip = (
        "Make every pixel of one key colour fully transparent. On an indexed "
        "image the key pixels on this layer become the transparent index, or, "
        "with no transparent entry, the key entry turns transparent on every layer."
    )

    def options_schema(self) -> tuple:
        low, high = TOLERANCE_RANGE
        return (
            ColourOption(
                name="key_colour",
                label="Key colour",
                default=DEFAULT_KEY_COLOUR,
                tip="The colour made transparent, on a truecolour document. Its alpha is ignored.",
            ),
            IndexOption(
                name="key_index",
                label="Key index",
                minimum=0,
                maximum=255,
                default=DEFAULT_KEY_INDEX,
                tip="The palette index made transparent, on an indexed document.",
            ),
            IntOption(
                name="tolerance",
                label="Tolerance",
                minimum=low,
                maximum=high,
                default=DEFAULT_TOLERANCE,
                suffix=" %",
                tip=(
                    "How far each of red, green and blue may be from the key and "
                    "still match. 0 % matches the key exactly."
                ),
                slider=True,
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Grey the half of the key pair that does not apply, and the
        tolerance on indexed. With no document, nothing can be wrong yet."""
        if document is not None:
            indexed = document.palette is not None
            if name == "tolerance" and indexed:
                return OptionState(False, self.option(name), reason=TOLERANCE_INDEXED_REASON)
            if name == "key_colour" and indexed:
                return OptionState(False, self.option(name), reason=KEY_COLOUR_INDEXED_REASON)
            if name == "key_index" and not indexed:
                return OptionState(False, self.option(name), reason=KEY_INDEX_TRUECOLOUR_REASON)
        return super().option_state(name, document)

    def availability(self, document) -> Availability:
        # The palette alone decides which indexed case runs, so this can.
        palette = document.palette
        if (
            palette is not None
            and document.selection is not None
            and palette.transparent_index is None
        ):
            return Availability(False, SELECTION_WITHOUT_TRANSPARENT_INDEX_REASON)
        return Availability(True)

    def written_layers(self, document, values):
        # The palette case is a palette edit, which a layer lock does not stop.
        # The nothing case is guarded anyway: it writes nothing, so no loss.
        palette = document.palette
        if palette is not None and indexed_case(palette, self._key_index(values, palette)) == (
            INDEXED_PALETTE
        ):
            return ()
        return (document.active_layer,)

    @staticmethod
    def _key_index(values, palette) -> int:
        index = int(values.get("key_index", DEFAULT_KEY_INDEX))
        return max(0, min(len(palette) - 1, index))

    @staticmethod
    def _truecolour_key(values) -> tuple[tuple, int]:
        key_rgb = tuple(values.get("key_colour", DEFAULT_KEY_COLOUR))[:3]
        limit = tolerance_to_limit(values.get("tolerance", DEFAULT_TOLERANCE))
        return key_rgb, limit

    def _region(self, values, document):
        """`region(pixels, rect, step=1)` for the pixel-writing cases, or None
        when the operation writes no pixels here. Both `apply` and the preview
        run it."""
        palette = document.palette
        selection = document.selection
        if palette is None:
            key_rgb, limit = self._truecolour_key(values)

            def region(pixels, rect: Rect, step: int = 1) -> np.ndarray:
                return _keyed_truecolour(pixels, rect, selection, key_rgb, limit, step)

            return region
        key = self._key_index(values, palette)
        if indexed_case(palette, key) != INDEXED_REWRITE:
            return None
        transparent = palette.transparent_index

        def region(pixels, rect: Rect, step: int = 1) -> np.ndarray:
            return _keyed_indices(pixels, rect, selection, key, transparent, step)

        return region

    def preview_alpha_transform(self, values, document):
        """The palette-alpha transform for the indexed palette case, None
        otherwise. `apply` builds its palette from this same transform."""
        palette = document.palette
        if palette is None:
            return None
        key = self._key_index(values, palette)
        if indexed_case(palette, key) != INDEXED_PALETTE:
            return None
        return partial(_zero_alpha_at, key=key)

    def preview_window(self, values, document):
        region = self._region(values, document)
        if region is None:
            return None
        pixels = document.layers[document.active_index].pixels
        return partial(region, pixels)

    def apply(self, document, values) -> bool:
        transform = self.preview_alpha_transform(values, document)
        if transform is not None:
            return self._apply_palette(document, transform)
        region = self._region(values, document)
        if region is None:
            return False
        index = document.active_index
        layer = document.layers[index]
        selection = document.selection
        rect = document.rect if selection is None else selection.bounds.intersect(document.rect)
        if rect.is_empty:
            return False
        keyed = region(layer.pixels, rect)
        if np.array_equal(keyed, layer.pixels[rect.slices()]):
            return False
        before = layer.clone_content()
        layer.pixels[rect.slices()] = keyed
        # touch() before record_snapshot, which itself does not touch: the
        # compositor's ordering rule (touch, then let the caller invalidate).
        layer.touch()
        commands.record_snapshot(document, before, index, description=DESCRIPTION)
        return True

    @staticmethod
    def _apply_palette(document, transform) -> bool:
        """Only the entries the transform changes are rewritten, through
        `with_entries`, so `trns_length` grows to cover the new alpha."""
        palette = document.palette
        alphas = transform(palette.alphas)
        changed = np.flatnonzero(alphas != palette.alphas)
        if changed.size == 0:
            return False
        new_palette = palette.with_entries(
            {
                int(i): (*(int(c) for c in palette.entries[i, :3]), int(alphas[i]))
                for i in changed
            }
        )
        return commands.set_palette(document, new_palette, description=DESCRIPTION)


__all__ = [
    "ColourKeyOperation",
    "indexed_case",
    "key_mask",
    "tolerance_to_limit",
]
