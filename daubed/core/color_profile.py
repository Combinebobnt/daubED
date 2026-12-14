"""A document's colour profile: which colour space its stored numbers claim.

**A label, never a lens.** The canvas shows stored numbers raw, every effect
and readout treats them as sRGB-encoded, and nothing here changes a pixel on
its own. A profile is carried so it is not lost, reported so the user knows
the image claims something other than sRGB, and converted only through
`to_srgb`/`palette_to_srgb` when the user explicitly asks.

**`ColorProfile` keeps the source facts verbatim**, not a normalised reading
of them: the decompressed ICC bytes, the `iCCP` name and its raw compressed
payload (so a malformed one still round-trips), the `sRGB` rendering intent,
the `gAMA` value and the raw `cHRM` payload. PNG's precedence decides what
the facts *mean* (`iCCP` overrides `sRGB`, which overrides `gAMA`/`cHRM`),
but the losing chunks are still kept, because a file carrying all three
should come back carrying all three.

**Only RGB profiles are carried.** A CMYK or Lab profile (a CMYK JPEG, say)
describes numbers this program never holds, since Pillow has already turned
them into RGB, so carrying it would attach a false claim to the document. A
greyscale profile is carried while the image arrived greyscale, which is the
only case it describes. The colour space is read from the ICC header itself,
so this check works without LittleCMS.

**sRGB equivalence is decided by transform, not by name.** Two profiles both
named "sRGB IEC61966-2.1" can differ, and a profile with another name can be
sRGB in all but name. An ICC profile is equivalent when converting a fixed
probe grid through it to Pillow's built-in sRGB moves no channel by more than
`EQUIVALENCE_TOLERANCE` levels: sRGB `iCCP`s found in real files differ
from the built-in one by at most 1 (LittleCMS 2.19), and the extra level is
headroom against another LittleCMS build. A
winning `sRGB` chunk, or `gAMA` 45454/45455 with no `cHRM`, is equivalent
without building anything.

**Pillow is imported lazily**, as `core/text_render.py` does, and LittleCMS
is optional: a Pillow built without it still opens every file. Equivalence
then falls back to the chunk rules plus "sRGB" appearing in the profile's
description, and conversion refuses with a sentence saying why.
"""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from daubed.core.palette import Palette

#: The PNG chunks a colour profile is read from, in precedence order. The
#: same four `core.document.INVALIDATED_BY["colour space change"]` names.
COLOR_CHUNK_TYPES = ("iCCP", "sRGB", "gAMA", "cHRM")

#: `gAMA` values that mean sRGB's own curve when nothing else is said: 1/2.2
#: rounds to 45455, and some writers truncate it to 45454.
SRGB_EQUIVALENT_GAMMAS = (45454, 45455)

#: The largest per-channel difference, in levels, a profile may make against
#: the built-in sRGB over `_probe_grid` and still count as sRGB.
EQUIVALENCE_TOLERANCE = 2

#: The most an `iCCP` payload may decompress to. Real profiles are a few
#: kilobytes to a few megabytes; anything past this is treated as unreadable
#: rather than allocated.
MAX_ICC_BYTES = 32 * 1024 * 1024

#: The one load warning for a carried profile that is not sRGB-equivalent.
TAGGED_WARNING = (
    "this image is tagged {description}. daubED shows and edits its stored "
    "colours as they are, so they may look less saturated than in a "
    "colour-managed viewer"
)
#: Said instead of `TAGGED_WARNING` for a profile that cannot be parsed.
UNREADABLE_WARNING = (
    "this image's colour profile cannot be read. daubED shows and edits its "
    "stored colours as they are"
)
#: Said when a profile is found and not carried.
NOT_KEPT_WARNING = (
    "this image's colour profile is for {space}, not RGB, so daubED does not "
    "keep it and the image opens untagged"
)

#: The one loss line every writer that cannot hold the document's profile
#: says, when that profile is not sRGB-equivalent (`profile_loss`). Worded for
#: an untagged file and for a BMP whose header says sRGB alike: a viewer reads
#: either as sRGB.
PROFILE_LOST = (
    "this image is tagged {description}, which this format cannot record, so "
    "the file will be read as sRGB and its colours may look different in a "
    "colour-managed viewer"
)
#: `PROFILE_LOST` for a profile that cannot be parsed, which has no
#: description worth repeating.
UNREADABLE_PROFILE_LOST = (
    "this image's colour profile cannot be read, and this format could not "
    "record it either, so the file will be read as sRGB"
)

#: The `iCCP` name a PNG save gives a profile that arrived without one (from a
#: JPEG, WebP, AVIF or TIFF), or whose own name a PNG cannot hold.
DEFAULT_ICCP_NAME = "ICC Profile"

#: Why `to_srgb` cannot run, worded for a user.
NO_LITTLECMS = (
    "this copy of daubED's image library was built without LittleCMS, so it "
    "cannot convert between colour profiles"
)
CANNOT_CONVERT_UNREADABLE = (
    "this image's colour profile cannot be read, so there is nothing to "
    "convert from"
)
CANNOT_CONVERT_CHUNKS_ONLY = (
    "this image is tagged with a gamma or primaries value but no ICC profile, "
    "which daubED cannot convert from"
)

#: ICC header colour-space signatures, as a reader would say them.
_SPACE_NAMES = {
    "RGB": "RGB",
    "GRAY": "greyscale",
    "CMYK": "CMYK",
    "CMY": "CMY",
    "Lab": "Lab",
    "XYZ": "XYZ",
    "YCbr": "YCbCr",
    "HSV": "HSV",
    "HLS": "HLS",
}


@dataclass(frozen=True)
class ColorProfile:
    """The colour facts a file stated, verbatim.

    `icc` is the uncompressed ICC profile, from an `iCCP` chunk or a
    JPEG/WebP/AVIF/TIFF embedding; `iccp_payload` is the raw `iCCP` payload
    (name, method byte and compressed profile) when it came from a PNG,
    present even when it could not be decompressed. `srgb_intent` is the
    `sRGB` chunk's rendering intent, `gamma` the `gAMA` value (100000 times
    the file gamma) and `chrm` the raw 32-byte `cHRM` payload.
    """

    icc: bytes | None = None
    icc_name: str | None = None
    iccp_payload: bytes | None = None
    srgb_intent: int | None = None
    gamma: int | None = None
    chrm: bytes | None = None

    @property
    def has_icc(self) -> bool:
        """Whether an ICC profile was stated at all, readable or not, which
        under PNG's precedence is what decides the meaning."""
        return self.icc is not None or self.iccp_payload is not None

    @property
    def readable(self) -> bool:
        """False only for a stated ICC profile that cannot be parsed, or (with
        LittleCMS) cannot be converted from: a profile that opens but builds
        no transform says nothing usable either."""
        if not self.has_icc:
            return True
        return self.icc is not None and _icc_readable(self.icc)

    @property
    def color_space(self) -> str | None:
        """The ICC header's colour space ("RGB", "GRAY"), or None when there
        is no readable ICC profile, in which case the facts are RGB ones."""
        if self.icc is None:
            return None
        return icc_color_space(self.icc)

    @property
    def description(self) -> str:
        """What the winning facts say, in words: the ICC profile's own
        description, "sRGB", "gamma 1.8", or "unreadable profile"."""
        if self.has_icc:
            if not self.readable:
                return "unreadable profile"
            return icc_description(self.icc) or self.icc_name or "embedded profile"
        if self.srgb_intent is not None:
            return "sRGB"
        if self.gamma is not None:
            text = _gamma_text(self.gamma)
            return f"{text} with custom primaries" if self.chrm is not None else text
        if self.chrm is not None:
            return "custom primaries"
        return "sRGB"

    @property
    def nbytes(self) -> int:
        """What an undo record holding this profile costs, so the history
        budget charges a multi-megabyte ICC profile like any other buffer."""
        return sum(
            len(value)
            for value in (self.icc, self.iccp_payload, self.chrm)
            if value is not None
        )


def _gamma_text(gamma: int) -> str:
    if gamma <= 0:
        return "an invalid gamma"
    return f"gamma {100000 / gamma:.2g}"


# ----------------------------------------------------------------------
# ICC header and tag reading, no LittleCMS needed
# ----------------------------------------------------------------------


def _icc_header_ok(icc: bytes) -> bool:
    return len(icc) >= 132 and icc[36:40] == b"acsp"


def icc_color_space(icc: bytes) -> str | None:
    """The colour space an ICC profile's header declares ("RGB", "GRAY",
    "CMYK"), or None when the bytes are not an ICC profile at all."""
    if not _icc_header_ok(icc):
        return None
    return icc[16:20].decode("latin-1").strip()


def space_name(space: str | None) -> str:
    """A header colour space as a sentence would say it."""
    if space is None:
        return "an unknown colour space"
    return _SPACE_NAMES.get(space, space)


@lru_cache(maxsize=32)
def icc_description(icc: bytes) -> str | None:
    """The profile's `desc` tag text (a v2 `desc` or a v4 `mluc`), or None.

    Read from the tag table directly rather than through LittleCMS, so the
    description is the same with or without it.
    """
    if not _icc_header_ok(icc):
        return None
    try:
        (count,) = struct.unpack_from(">I", icc, 128)
        for i in range(min(count, 1024)):
            signature, offset, size = struct.unpack_from(">4sII", icc, 132 + 12 * i)
            if signature != b"desc":
                continue
            tag = icc[offset : offset + size]
            if tag[:4] == b"desc":
                (length,) = struct.unpack_from(">I", tag, 8)
                text = tag[12 : 12 + length].split(b"\x00", 1)[0].decode("latin-1")
            elif tag[:4] == b"mluc":
                (records,) = struct.unpack_from(">I", tag, 8)
                if records == 0:
                    return None
                length, start = struct.unpack_from(">II", tag, 16 + 4)
                text = tag[start : start + length].decode("utf-16-be")
            else:
                return None
            return text.strip() or None
    except (struct.error, UnicodeDecodeError):
        return None
    return None


# ----------------------------------------------------------------------
# Building a profile from what a file stated
# ----------------------------------------------------------------------


def parse_iccp(payload: bytes) -> tuple[str | None, bytes | None]:
    """An `iCCP` payload's (name, decompressed profile). The profile is None
    when the payload is malformed (no name terminator, an unknown method, a
    bad zlib stream, or one past `MAX_ICC_BYTES`), and the name is None
    when it cannot be found."""
    end = payload.find(b"\x00")
    if end < 1 or end > 79 or end + 1 >= len(payload):
        return None, None
    name = payload[:end].decode("latin-1")
    if payload[end + 1] != 0:
        return name, None
    stream = zlib.decompressobj()
    try:
        icc = stream.decompress(payload[end + 2 :], MAX_ICC_BYTES)
    except zlib.error:
        return name, None
    if stream.unconsumed_tail or not stream.eof:
        return name, None
    return name, icc


def _keepable(space: str | None, greyscale: bool) -> bool:
    return space == "RGB" or (space == "GRAY" and greyscale)


def profile_from_png_chunks(
    ancillary: Iterable[tuple[str, bytes]], *, greyscale: bool
) -> tuple[ColorProfile | None, list[str]]:
    """The profile a PNG's colour chunks state, and the load warnings it
    earns. `ancillary` is the (name, payload) pairs as read; the first chunk
    of each type counts. `greyscale` says the image arrived greyscale, the
    one case a greyscale ICC profile describes.

    A malformed `sRGB`, `gAMA` or `cHRM` payload is ignored rather than
    refused: none of them changes a pixel, and the chunk itself is still kept
    verbatim in `ancillary`.
    """
    found: dict[str, bytes] = {}
    for name, payload in ancillary:
        if name in COLOR_CHUNK_TYPES and name not in found:
            found[name] = payload
    if not found:
        return None, []

    warnings: list[str] = []
    icc = icc_name = iccp_payload = None
    if "iCCP" in found:
        icc_name, icc = parse_iccp(found["iCCP"])
        space = icc_color_space(icc) if icc is not None else None
        if icc is not None and space is not None and not _keepable(space, greyscale):
            warnings.append(NOT_KEPT_WARNING.format(space=space_name(space)))
            icc = icc_name = None
        else:
            iccp_payload = found["iCCP"]
    srgb = found.get("sRGB")
    gama = found.get("gAMA")
    chrm = found.get("cHRM")
    profile = ColorProfile(
        icc=icc,
        icc_name=icc_name,
        iccp_payload=iccp_payload,
        srgb_intent=srgb[0] if srgb is not None and len(srgb) == 1 else None,
        gamma=struct.unpack(">I", gama)[0] if gama is not None and len(gama) == 4 else None,
        chrm=chrm if chrm is not None and len(chrm) == 32 else None,
    )
    if profile == ColorProfile():
        return None, warnings
    warning = load_warning(profile)
    if warning is not None:
        warnings.append(warning)
    return profile, warnings


def profile_from_icc(
    icc: bytes | None, *, greyscale: bool
) -> tuple[ColorProfile | None, list[str]]:
    """The profile an embedded ICC profile states (JPEG, WebP, AVIF, TIFF),
    and the load warnings it earns. An empty or absent profile is untagged."""
    if not icc:
        return None, []
    space = icc_color_space(icc)
    if space is not None and not _keepable(space, greyscale):
        return None, [NOT_KEPT_WARNING.format(space=space_name(space))]
    profile = ColorProfile(icc=bytes(icc))
    warning = load_warning(profile)
    return profile, [] if warning is None else [warning]


# ----------------------------------------------------------------------
# What a save writes, or says it cannot
# ----------------------------------------------------------------------


def embeddable_icc(profile: ColorProfile | None) -> bytes | None:
    """The ICC bytes a JPEG, WebP, AVIF or TIFF save embeds for `profile`, or
    None when there are none to embed.

    Those writers always store RGB samples, so a greyscale profile, which
    describes one channel, is left out rather than attached to numbers it
    does not describe. So is a profile that cannot be read: embedded, it
    would be garbage no reader can use, and `profile_loss` then names it as
    `UNREADABLE_PROFILE_LOST`. Only a PNG keeps such bytes, as the `iCCP`
    payload they came in.
    """
    if profile is None or profile.icc is None or not profile.readable:
        return None
    if icc_color_space(profile.icc) != "RGB":
        return None
    return profile.icc


def _iccp_name(name: str | None) -> bytes:
    """`name` as an `iCCP` keyword, or `DEFAULT_ICCP_NAME` when there is none
    or it breaks the spec's rule (1 to 79 Latin-1 characters, no leading,
    trailing or doubled space, no control character)."""
    if name:
        try:
            raw = name.encode("latin-1")
        except UnicodeEncodeError:
            raw = b""
        ok = (
            1 <= len(raw) <= 79
            and raw == raw.strip(b" ")
            and b"  " not in raw
            and all(32 <= c <= 126 or c >= 161 for c in raw)
        )
        if ok:
            return raw
    return DEFAULT_ICCP_NAME.encode("latin-1")


def iccp_payload_for(profile: ColorProfile) -> bytes | None:
    """The `iCCP` payload a PNG save writes for `profile`, or None.

    The payload the profile was read from, verbatim, whenever it still says
    what the profile says (so a malformed one survives); otherwise one built
    from the ICC bytes under the profile's name.
    """
    if profile.iccp_payload is not None:
        name, icc = parse_iccp(profile.iccp_payload)
        if icc == profile.icc and (profile.icc_name is None or name == profile.icc_name):
            return profile.iccp_payload
    if profile.icc is None:
        return None
    return _iccp_name(profile.icc_name) + b"\x00\x00" + zlib.compress(profile.icc)


def png_chunks_for(
    profile: ColorProfile | None, *, include_iccp: bool = True
) -> dict[str, bytes]:
    """The colour chunk payloads, by type, that state `profile` in a PNG."""
    if profile is None:
        return {}
    chunks: dict[str, bytes] = {}
    payload = iccp_payload_for(profile) if include_iccp else None
    if payload is not None:
        chunks["iCCP"] = payload
    if profile.srgb_intent is not None:
        chunks["sRGB"] = bytes((profile.srgb_intent,))
    if profile.gamma is not None:
        chunks["gAMA"] = struct.pack(">I", profile.gamma)
    if profile.chrm is not None:
        chunks["cHRM"] = profile.chrm
    return chunks


def profile_loss(profile: ColorProfile | None, *, holds_icc: bool = False) -> str | None:
    """The one loss line a writer says about `profile`, or None.

    Nothing for an untagged or sRGB-equivalent profile: untagged already
    means sRGB, so nothing visible is lost. `holds_icc` is for a writer that
    embeds an ICC profile (JPEG, WebP, AVIF, TIFF): it loses only a profile
    with no RGB ICC bytes to embed, such as a PNG tagged by `gAMA` or `cHRM`
    alone, or one whose ICC profile cannot be read.
    """
    if is_srgb_equivalent(profile):
        return None
    if holds_icc and embeddable_icc(profile) is not None:
        return None
    if not profile.readable:
        return UNREADABLE_PROFILE_LOST
    return PROFILE_LOST.format(description=profile.description)


def load_warning(profile: ColorProfile | None) -> str | None:
    """The one sentence an open says about a carried profile, or None for an
    untagged or sRGB-equivalent one."""
    if profile is None:
        return None
    if not profile.readable:
        return UNREADABLE_WARNING
    if is_srgb_equivalent(profile):
        return None
    return TAGGED_WARNING.format(description=profile.description)


# ----------------------------------------------------------------------
# LittleCMS
# ----------------------------------------------------------------------


@lru_cache(maxsize=1)
def lcms_available() -> bool:
    """Whether Pillow was built with LittleCMS."""
    try:
        from PIL import features

        return bool(features.check("littlecms2"))
    except Exception:
        return False


@lru_cache(maxsize=32)
def _icc_readable(icc: bytes) -> bool:
    if not _icc_header_ok(icc):
        return False
    if not lcms_available():
        return True
    try:
        _transform(icc)
    except Exception:
        return False
    return True


def _open_profile(icc: bytes):
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(io.BytesIO(icc))


@lru_cache(maxsize=8)
def _transform(icc: bytes):
    """A cached `icc` to built-in sRGB transform: relative colorimetric with
    black point compensation, from RGB, or from L for a greyscale profile."""
    from PIL import ImageCms

    in_mode = "L" if icc_color_space(icc) == "GRAY" else "RGB"
    return ImageCms.buildTransform(
        _open_profile(icc),
        ImageCms.createProfile("sRGB"),
        in_mode,
        "RGB",
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
    )


def _apply(icc: bytes, rgb: np.ndarray) -> np.ndarray:
    """`rgb` (h, w, 3) uint8 through the profile's transform, as (h, w, 3).

    A greyscale profile is a tone curve with no primaries, so it is applied
    to each channel on its own, through a 256-entry table: reading one
    channel as the grey level would flatten any colour painted since load.
    """
    from PIL import Image, ImageCms

    transform = _transform(icc)
    if icc_color_space(icc) == "GRAY":
        ramp = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(1, 256), mode="L")
        table = np.asarray(ImageCms.applyTransform(ramp, transform), dtype=np.uint8)
        return table[0, :, 0][rgb]
    image = Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")
    return np.asarray(ImageCms.applyTransform(image, transform), dtype=np.uint8)


def _probe_grid() -> np.ndarray:
    """Every red level against 16 green and 16 blue levels, (4096, 16, 3)."""
    red = np.arange(256, dtype=np.uint8)
    steps = np.arange(0, 256, 17, dtype=np.uint8)
    r, g, b = np.meshgrid(red, steps, steps, indexing="ij")
    return np.stack([r, g, b], axis=-1).reshape(256 * 16, 16, 3)


@lru_cache(maxsize=32)
def _icc_is_srgb(icc: bytes) -> bool:
    grid = _probe_grid()
    if icc_color_space(icc) == "GRAY":
        grid = np.repeat(grid[:, :, :1], 3, axis=2)
    try:
        out = _apply(icc, grid)
    except Exception:
        return False
    difference = np.abs(out.astype(np.int16) - grid.astype(np.int16)).max()
    return int(difference) <= EQUIVALENCE_TOLERANCE


def is_srgb_equivalent(profile: ColorProfile | None) -> bool:
    """Whether `profile` says nothing an untagged image does not: None, a
    winning `sRGB` chunk, `gAMA` 45454/45455 with no `cHRM`, or an ICC
    profile that moves no probe colour more than `EQUIVALENCE_TOLERANCE`
    levels against the built-in sRGB. Memoised on the profile bytes.

    An unreadable ICC profile is not equivalent: what it says is unknown.
    """
    if profile is None:
        return True
    if profile.has_icc:
        if not profile.readable:
            return False
        if not lcms_available():
            names = f"{profile.description} {profile.icc_name or ''}"
            return "srgb" in names.lower()
        return _icc_is_srgb(profile.icc)
    if profile.srgb_intent is not None:
        return True
    if profile.gamma is not None:
        return profile.gamma in SRGB_EQUIVALENT_GAMMAS and profile.chrm is None
    return profile.chrm is None


@lru_cache(maxsize=32)
def _icc_pair_close(one: bytes, other: bytes) -> bool:
    if icc_color_space(one) != icc_color_space(other):
        return False
    grid = _probe_grid()
    try:
        a, b = _apply(one, grid), _apply(other, grid)
    except Exception:
        return False
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()) <= EQUIVALENCE_TOLERANCE


def same_space(one: ColorProfile | None, other: ColorProfile | None) -> bool:
    """Whether two tags read stored numbers alike: both sRGB-equivalent, or
    equal, or two readable ICC profiles that send every probe colour within
    `EQUIVALENCE_TOLERANCE` of each other. The last makes two copies of
    Display P3 that differ only in header bytes (a date, a copyright) one
    space. Without LittleCMS it falls back to comparing descriptions."""
    if is_srgb_equivalent(one) and is_srgb_equivalent(other):
        return True
    if one is None or other is None:
        return False
    if one == other or (one.icc is not None and one.icc == other.icc):
        return True
    if one.icc is None or other.icc is None or not (one.readable and other.readable):
        return False
    if not lcms_available():
        return one.description == other.description
    return _icc_pair_close(one.icc, other.icc)


def conversion_refusal(profile: ColorProfile | None) -> str | None:
    """Why `to_srgb` cannot convert from `profile`, worded for a user, or
    None when it can. Untagged or sRGB-equivalent profiles convert (to an
    unchanged copy); deciding whether converting is worth offering is the
    caller's question."""
    if profile is None or not profile.has_icc:
        if profile is None or is_srgb_equivalent(profile):
            return None
        return CANNOT_CONVERT_CHUNKS_ONLY
    if not profile.readable:
        return CANNOT_CONVERT_UNREADABLE
    if not lcms_available():
        return NO_LITTLECMS
    return None


class ProfileConversionRefused(ValueError):
    """A conversion `conversion_refusal` says cannot run; the message is
    that sentence."""


def to_srgb(rgba: np.ndarray, profile: ColorProfile | None) -> np.ndarray:
    """A new (h, w, 4) uint8 array: `rgba`'s colour converted from `profile`
    to sRGB (relative colorimetric, black point compensation), alpha copied
    byte for byte. An untagged or chunk-only sRGB profile returns a copy.

    Raises `ProfileConversionRefused` with `conversion_refusal`'s sentence.
    """
    reason = conversion_refusal(profile)
    if reason is not None:
        raise ProfileConversionRefused(reason)
    out = np.array(rgba, dtype=np.uint8, copy=True)
    if profile is None or not profile.has_icc or out.size == 0:
        return out
    out[:, :, :3] = _apply(profile.icc, rgba[:, :, :3])
    return out


def palette_to_srgb(palette: Palette, profile: ColorProfile | None) -> Palette:
    """`palette` with every entry's colour converted as `to_srgb` converts a
    pixel, alpha and `trns_length` unchanged. Entries are converted one by
    one and independently, so two distinct entries may come out equal (a
    gamut clip); the indices pointing at them still differ."""
    entries = to_srgb(palette.entries.reshape(1, -1, 4), profile).reshape(-1, 4)
    return Palette(entries=entries, trns_length=palette.trns_length)


# ----------------------------------------------------------------------
# Image > Color Profile: what it shows and offers
# ----------------------------------------------------------------------

#: What Assign sRGB tags a document with: an `sRGB` chunk, perceptual intent,
#: the form most sRGB-tagged PNGs carry. A JPEG, WebP, AVIF or TIFF save
#: writes it as untagged, which every viewer reads the same way.
SRGB_TAG = ColorProfile(srgb_intent=0)

#: Why Convert to sRGB is not offered, beyond `conversion_refusal`'s reasons.
NOTHING_TO_CONVERT_UNTAGGED = (
    "this image is untagged, which already means sRGB, so there is nothing "
    "to convert"
)
NOTHING_TO_CONVERT_SRGB = (
    "this image is already tagged as sRGB, so there is nothing to convert"
)

#: Why an `.icc` file is refused for Assign.
ICC_FILE_TOO_LARGE = "this file is too large to be a colour profile"
ICC_FILE_NOT_A_PROFILE = "this file is not an ICC colour profile"
ICC_FILE_NOT_RGB = (
    "this profile is for {space}, not RGB, so it cannot describe this image's "
    "colours"
)
ICC_FILE_UNREADABLE = "this colour profile cannot be read"

#: Said in place of `TAGGED_WARNING` when the open-time preference converted
#: a truecolour image, naming the way back to the stored numbers.
CONVERTED_ON_OPEN_WARNING = (
    "this image was tagged {description} and was converted to sRGB as it "
    "opened. To edit its stored colours instead, set Images tagged with "
    "another colour profile to Keep in Preferences and open it again"
)
#: Said in place of `TAGGED_WARNING` when that preference asks for conversion
#: and the image is indexed, or was indexed in the file: a palette's numbers
#: are the asset, so they change only by an explicit command.
INDEXED_NOT_CONVERTED_WARNING = (
    "this image is tagged {description}. An indexed image is never converted "
    "as it opens, so daubED shows its stored colours as they are; Image > "
    "Color Profile... converts them to sRGB"
)
#: The same for a .daub document: its tag is one its author saved it with,
#: so opening it under the preference does not rewrite its numbers either.
NATIVE_NOT_CONVERTED_WARNING = (
    "this image is tagged {description}. A .daub document is never converted "
    "as it opens, so daubED shows its stored colours as they are; Image > "
    "Color Profile... converts them to sRGB"
)


#: Said when Import Layers or Import Sprite Sheet converted a tagged truecolour
#: source to sRGB under the same preference, before it became layers.
IMPORT_CONVERTED_NOTE = (
    "an imported image tagged {description} was converted to sRGB as it was "
    "imported"
)
#: Said when an imported image's colours are in a different space from the
#: document receiving them and were not converted.
IMPORT_KEPT_NOTE = (
    "an imported image's colours are {source}, not this image's {target}, "
    "and were imported as stored, so they may look different here"
)
#: Said when an imported image's profile cannot be read.
IMPORT_UNREADABLE_NOTE = (
    "an imported image's colour profile cannot be read, so its colours were "
    "imported as stored"
)


def space_text(profile: ColorProfile | None) -> str:
    """A profile named as a colour space: "sRGB" for an untagged or
    sRGB-equivalent one, otherwise its description."""
    return "sRGB" if is_srgb_equivalent(profile) else profile.description


def open_warnings(profile: ColorProfile | None) -> tuple[str, ...]:
    """Every sentence an open can have said about `profile` as a tag still
    carried: `load_warning`'s, or a not-converted sentence in its place.
    What an Assign or Convert takes back once the tag is gone."""
    said = load_warning(profile)
    if said is None:
        return ()
    if not profile.readable:
        return (said,)
    return (
        said,
        INDEXED_NOT_CONVERTED_WARNING.format(description=profile.description),
        NATIVE_NOT_CONVERTED_WARNING.format(description=profile.description),
    )


def tag_text(profile: ColorProfile | None) -> str:
    """The document's tag as Image > Color Profile names it: "Untagged
    (shown as sRGB)", "sRGB", "Display P3 (embedded profile, 536 bytes)",
    "Gamma 2.2 only" or "Unreadable profile"."""
    if profile is None:
        return "Untagged (shown as sRGB)"
    if profile.has_icc:
        if not profile.readable:
            return "Unreadable profile"
        return f"{profile.description} (embedded profile, {len(profile.icc)} bytes)"
    if profile.srgb_intent is not None:
        return "sRGB"
    text = profile.description
    text = text[:1].upper() + text[1:]
    return f"{text} only" if profile.chrm is None else text


def convert_unavailable(profile: ColorProfile | None) -> str | None:
    """Why Convert to sRGB is not offered for `profile`, worded for a user,
    or None when it is: the tag is present, readable, not sRGB-equivalent,
    and `conversion_refusal` has nothing against it."""
    if profile is None:
        return NOTHING_TO_CONVERT_UNTAGGED
    if profile.readable and is_srgb_equivalent(profile):
        return NOTHING_TO_CONVERT_SRGB
    return conversion_refusal(profile)


class ProfileFileRefused(ValueError):
    """An `.icc` file Assign will not use; the message says why."""


def profile_from_icc_file(data: bytes) -> ColorProfile:
    """The profile an `.icc` file holds, for Assign, or `ProfileFileRefused`.

    Accepted only when it is an RGB profile that parses (through LittleCMS,
    where Pillow has it): a profile that cannot be read or describes other
    numbers would attach a claim nothing can act on.
    """
    if len(data) > MAX_ICC_BYTES:
        raise ProfileFileRefused(ICC_FILE_TOO_LARGE)
    space = icc_color_space(data)
    if space is None:
        raise ProfileFileRefused(ICC_FILE_NOT_A_PROFILE)
    if space != "RGB":
        raise ProfileFileRefused(ICC_FILE_NOT_RGB.format(space=space_name(space)))
    profile = ColorProfile(icc=bytes(data))
    if not profile.readable:
        raise ProfileFileRefused(ICC_FILE_UNREADABLE)
    return profile


@dataclass(frozen=True)
class SrgbConversion:
    """What `commands.convert_to_srgb` did. `collisions` counts the entries of
    the converted palette (the document's own when `indexed`, else the
    remembered one Save Back as Indexed and Convert to Indexed use) that a
    gamut clip merged with another, as `palette_collisions` does."""

    indexed: bool
    collisions: int = 0

    @property
    def message(self) -> str:
        """The result line the status bar shows, short enough that the
        collision count survives the bar's eliding at the default width."""
        done = "Converted the palette to sRGB" if self.indexed else "Converted to sRGB"
        if not self.collisions:
            return f"{done}; every pixel keeps its index." if self.indexed else f"{done}."
        where = "palette" if self.indexed else "remembered palette"
        return f"{done}; {self.collisions} {where} entries that differed now share a colour."


def palette_collisions(before: Palette, after: Palette) -> int:
    """How many entries of `after` share their colour (alpha included) with
    another entry they differed from in `before`: what a gamut clip merged.
    Two entries clipped to one colour count 2; entries already equal before
    count nothing, since nothing changed between them."""
    old = np.ascontiguousarray(before.entries).view(np.uint32).reshape(-1)
    new = np.ascontiguousarray(after.entries).view(np.uint32).reshape(-1)
    merged = (new[:, None] == new[None, :]) & (old[:, None] != old[None, :])
    return int(merged.any(axis=1).sum())
