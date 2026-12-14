"""Set All Alpha to Max: harden soft alpha, without disturbing the silhouette.

There is no other way to make an image opaque in this program: `Layer.opacity`
is a composite property and the Eraser only ever adds transparency, so art
arriving through a soft-alpha door (ORA, WebP, a PNG from another editor) has
had nowhere to go. Alpha space rather than colour space, so it runs through
`alpha_space.apply_alpha_transform` and never sees an RGB channel.

**This operation never lowers an alpha value.** That is the axis it differs
from the hard alpha threshold on, and the reason the two are separate rows
sharing one seam rather than one row with a mode.

**On an indexed document `include_transparent` is forced off in the builder
`apply` and the preview share, not merely greyed in the dialog.** Raising a
fully-transparent palette entry to opaque would punch the silhouette out of
every sprite using it, and a Doom
palette's transparent index (usually 247, which repeats the black at index 0) can
duplicate an opaque colour, so the result would not even be visibly wrong. The dialog greying is a
second, cosmetic layer over the refusal in `apply`, never the only one.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import BoolOption, OptionState
from daubed.ops.alpha_space import (
    apply_alpha_transform,
    refuse_indexed_selection_for_alpha,
)
from daubed.ops.base import (
    CATEGORY_ALPHA,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)

DESCRIPTION = "Set All Alpha to Max"

DEFAULT_INCLUDE_TRANSPARENT = False

INDEXED_INCLUDE_UNAVAILABLE_REASON = (
    "Not on an indexed image: raising a fully transparent palette entry to "
    "opaque would fill in the sprite's silhouette."
)


def raise_alpha(alpha: np.ndarray, include_transparent: bool) -> np.ndarray:
    """The alpha transform `apply_alpha_transform` runs."""
    if include_transparent:
        return np.full_like(alpha, 255)
    return np.where(alpha > 0, np.uint8(255), alpha).astype(np.uint8)


class SetAlphaMaxOperation(Operation):
    name = "set_alpha_max"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Set All Alpha to Max"
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_ALPHA
    icon = "adjust-set-alpha-max"
    status_tip = (
        "Make every partly transparent pixel fully opaque. Optionally fills "
        "in fully transparent pixels too, revealing whatever colour is "
        "stored under them."
    )

    def options_schema(self) -> tuple:
        return (
            BoolOption(
                name="include_transparent",
                label="Include fully transparent pixels",
                default=DEFAULT_INCLUDE_TRANSPARENT,
                tip=(
                    "Also make fully transparent pixels opaque, showing the "
                    "colour stored under them. Off by default: on art that "
                    "has been through a blur, that colour is usually black."
                ),
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Grey the destructive half on an indexed document.

        The `document is not None` guard is load-bearing rather than
        defensive: the base signature defaults `document` to `None` and the
        zero-document construction path calls it that way, so reading
        `document.palette` unguarded raises there.
        """
        if (
            name == "include_transparent"
            and document is not None
            and document.palette is not None
        ):
            return OptionState(False, False, reason=INDEXED_INCLUDE_UNAVAILABLE_REASON)
        return super().option_state(name, document)

    def availability(self, document) -> Availability:
        return refuse_indexed_selection_for_alpha(document)

    def preview_alpha_transform(self, values, document):
        """The same alpha transform `apply` runs, indexed refusal included,
        so the preview never fills in a silhouette the commit keeps."""
        include_transparent = bool(
            values.get("include_transparent", DEFAULT_INCLUDE_TRANSPARENT)
        )
        if document.palette is not None:
            include_transparent = False
        return partial(raise_alpha, include_transparent=include_transparent)

    def apply(self, document, values) -> bool:
        transform = self.preview_alpha_transform(values, document)
        return apply_alpha_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "INDEXED_INCLUDE_UNAVAILABLE_REASON",
    "SetAlphaMaxOperation",
    "raise_alpha",
]
