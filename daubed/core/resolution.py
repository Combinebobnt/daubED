"""Physical resolution: one document field serving three formats' vocabularies.

PNG's `pHYs`, TIFF's `XResolution`/`YResolution`/`ResolutionUnit` and JFIF's
density all say the same thing in different units, so this is one shared value
type rather than three format-specific ones.

**`Fraction`, not float, and the value stays in the unit the file used.**
`pHYs` is two uint32 pixels-per-metre, TIFF's is a rational and JFIF's a
uint16. Storing a float DPI would turn 3780 pixels per metre into 96.012 dpi
and back into a rounding gamble on thousands of files. Conversion between all
four unit members is exact in `Fraction` (an inch is 254/10000 of a metre), so
keeping the source's own unit loses nothing. This is the same rule the indexed
pixel path follows: keep what the file said, never re-derive it.

`PHYS_CHUNK_TYPE` lives here rather than beside `GRAB_CHUNK_TYPE` in
`io/ext_chunks.py` because `core/history/commands.py` needs it and `core/`
importing `io/` would run dependencies the wrong way; `io/ext_chunks.py`
imports it from here instead of declaring a second copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

#: PNG's physical-pixel-dimensions chunk. Here rather than in `io/` so the
#: history tier can name it without importing a codec module.
PHYS_CHUNK_TYPE = "pHYs"


class ResolutionUnit(Enum):
    """The union of the three formats' unit vocabularies."""

    #: `pHYs` unit 0, TIFF 1, JFIF 0: an aspect ratio, not a physical size.
    UNKNOWN = "unknown"
    #: `pHYs` unit 1.
    METRE = "metre"
    #: TIFF 2, JFIF 1.
    INCH = "inch"
    #: TIFF 3, JFIF 2.
    CM = "cm"


@dataclass(frozen=True)
class Resolution:
    """A physical resolution in whichever unit the file stored it.

    `x != y` is legal: non-square pixels are real. `unit is UNKNOWN` is legal
    too, and means the pair is an aspect ratio with no physical size attached,
    which is exactly what `pHYs` unit 0 says.
    """

    x: Fraction
    y: Fraction
    unit: ResolutionUnit
