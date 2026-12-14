"""Minimal ICC v2 matrix-shaper profiles, built byte by byte for the colour
profile tests.

Not a test module itself. Pillow's `ImageCms.createProfile` builds only sRGB,
LAB and XYZ, so a wide-gamut profile has to come from somewhere. The
generated corpus (`tools/make_corpus.py`) builds its `iCCP` files from here too.

**The transfer curve is a `para` type 3 curve, sRGB's real piecewise
function**, not a single-gamma `curv`: a plain gamma of 2.2 differs from
sRGB's curve by up to 9 levels, which would make the sRGB-primaries profile
classify as not sRGB-equivalent and leave the test unable to tell a working
classifier from a broken one.

Built independently of `daubed.core.color_profile`, which only reads profiles,
so a test comparing the two is not comparing the module with itself.
"""

from __future__ import annotations

import struct

import numpy as np

#: CIE xy chromaticities of the red, green and blue primaries.
SRGB_PRIMARIES = ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060))
P3_PRIMARIES = ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060))
D65_XY = (0.3127, 0.3290)

#: The ICC profile connection space white, D50, as XYZ.
D50_XYZ = (0.9642, 1.0, 0.8249)

#: sRGB's transfer function as `para` function type 3 parameters:
#: Y = (aX + b)^g for X >= d, else Y = cX.
SRGB_PARA = (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)

_BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)


def _s15f16(value: float) -> bytes:
    return struct.pack(">i", int(round(value * 65536)))


def _xyz_of(xy: tuple[float, float]) -> np.ndarray:
    x, y = xy
    return np.array([x / y, 1.0, (1 - x - y) / y])


def _colorants(primaries, white_xy) -> np.ndarray:
    """The RGB to XYZ matrix for these primaries and white, adapted to D50
    with Bradford, columns being the red, green and blue colorants."""
    columns = np.stack([_xyz_of(p) for p in primaries], axis=1)
    scale = np.linalg.solve(columns, _xyz_of(white_xy))
    to_xyz = columns * scale
    source_cone = _BRADFORD @ _xyz_of(white_xy)
    target_cone = _BRADFORD @ np.array(D50_XYZ)
    adapt = np.linalg.inv(_BRADFORD) @ np.diag(target_cone / source_cone) @ _BRADFORD
    return adapt @ to_xyz


def _xyz_tag(xyz) -> bytes:
    return b"XYZ " + bytes(4) + b"".join(_s15f16(v) for v in xyz)


def _para_tag(params) -> bytes:
    return b"para" + bytes(4) + struct.pack(">HH", 3, 0) + b"".join(
        _s15f16(v) for v in params
    )


def _desc_tag(text: str) -> bytes:
    ascii_text = text.encode("ascii") + b"\x00"
    return (
        b"desc"
        + bytes(4)
        + struct.pack(">I", len(ascii_text))
        + ascii_text
        + struct.pack(">II", 0, 0)  # no Unicode description
        + struct.pack(">HB", 0, 0)  # no ScriptCode description
        + bytes(67)
    )


def _text_tag(text: str) -> bytes:
    return b"text" + bytes(4) + text.encode("ascii") + b"\x00"


def _assemble(color_space: bytes, tags: list[tuple[bytes, bytes]]) -> bytes:
    """Header, tag table and 4-byte-aligned tag data."""
    table_size = 4 + 12 * len(tags)
    offset = 128 + table_size
    table = struct.pack(">I", len(tags))
    data = b""
    for signature, payload in tags:
        pad = (-len(payload)) % 4
        table += signature + struct.pack(">II", offset + len(data), len(payload))
        data += payload + bytes(pad)
    size = 128 + table_size + len(data)
    header = (
        struct.pack(">I", size)
        + bytes(4)  # preferred CMM
        + struct.pack(">I", 0x02100000)  # version 2.1
        + b"mntr"
        + color_space
        + b"XYZ "
        + struct.pack(">6H", 2026, 1, 1, 0, 0, 0)
        + b"acsp"
        + bytes(4)  # platform
        + bytes(4)  # flags
        + bytes(4)  # manufacturer
        + bytes(4)  # model
        + bytes(8)  # attributes
        + struct.pack(">I", 0)  # perceptual intent
        + b"".join(_s15f16(v) for v in D50_XYZ)
        + bytes(4)  # creator
        + bytes(16)  # profile id
        + bytes(28)
    )
    assert len(header) == 128
    return header + table + data


def matrix_shaper_profile(
    primaries=SRGB_PRIMARIES,
    *,
    description: str = "Fixture RGB",
    white_xy=D65_XY,
    para=SRGB_PARA,
) -> bytes:
    """A v2 RGB display profile: colorants from `primaries` and `white_xy`
    adapted to D50, the same `para` curve on all three channels."""
    colorants = _colorants(primaries, white_xy)
    curve = _para_tag(para)
    return _assemble(
        b"RGB ",
        [
            (b"desc", _desc_tag(description)),
            (b"cprt", _text_tag("No copyright, test fixture")),
            (b"wtpt", _xyz_tag(D50_XYZ)),
            (b"rXYZ", _xyz_tag(colorants[:, 0])),
            (b"gXYZ", _xyz_tag(colorants[:, 1])),
            (b"bXYZ", _xyz_tag(colorants[:, 2])),
            (b"rTRC", curve),
            (b"gTRC", curve),
            (b"bTRC", curve),
        ],
    )


def srgb_profile() -> bytes:
    return matrix_shaper_profile(SRGB_PRIMARIES, description="Fixture sRGB")


def p3_profile() -> bytes:
    return matrix_shaper_profile(P3_PRIMARIES, description="Display P3")


def grey_profile(*, para=SRGB_PARA, description: str = "Fixture Grey") -> bytes:
    """A v2 greyscale display profile with one `para` curve."""
    return _assemble(
        b"GRAY",
        [
            (b"desc", _desc_tag(description)),
            (b"cprt", _text_tag("No copyright, test fixture")),
            (b"wtpt", _xyz_tag(D50_XYZ)),
            (b"kTRC", _para_tag(para)),
        ],
    )


def header_only_profile(color_space: bytes) -> bytes:
    """A profile that is only a well-formed header and an empty tag table,
    for a colour space (CMYK, Lab) whose real profiles need lookup tables
    this helper does not build. Enough for any check that reads the header."""
    return _assemble(color_space, [(b"desc", _desc_tag(f"Fixture {color_space!r}"))])
