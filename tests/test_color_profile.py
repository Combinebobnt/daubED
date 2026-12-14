"""The colour profile value type: what a set of colour facts means, whether it
is sRGB in all but name, and the conversion to sRGB.

The wide-gamut cases use `tests/icc_fixture.py`'s hand-built profiles, so
nothing here needs the corpus; the generated corpus's P3 and sRGB files are
classified in `tests/test_png_corpus.py`.
"""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest

from daubed.core import color_profile as cp
from daubed.core.color_profile import ColorProfile
from daubed.core.document import INVALIDATED_BY
from daubed.core.palette import Palette
from tests import icc_fixture

SRGB_ICC = icc_fixture.srgb_profile()
P3_ICC = icc_fixture.p3_profile()
GREY_ICC = icc_fixture.grey_profile()
CMYK_ICC = icc_fixture.header_only_profile(b"CMYK")

#: A cHRM payload, the sRGB primaries and D65 white, as the spec stores them.
SRGB_CHRM = struct.pack(
    ">8I", 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000
)


def iccp(icc: bytes, name: bytes = b"ICC Profile") -> bytes:
    return name + b"\x00\x00" + zlib.compress(icc)


# ----------------------------------------------------------------------
# The fixture profiles themselves
# ----------------------------------------------------------------------


def test_littlecms_parses_both_fixture_profiles():
    """Without this the equivalence tests below could pass on two profiles
    LittleCMS rejects outright, which classify as unreadable, not as P3."""
    from PIL import ImageCms

    assert cp.lcms_available()
    for icc, space in ((SRGB_ICC, "RGB"), (P3_ICC, "RGB"), (GREY_ICC, "GRAY")):
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        assert profile.profile.xcolor_space.strip() == space
        assert cp.icc_color_space(icc) == space


def test_the_description_is_read_from_the_profile_itself():
    assert cp.icc_description(P3_ICC) == "Display P3"
    assert ColorProfile(icc=P3_ICC).description == "Display P3"
    assert ColorProfile(icc=SRGB_ICC).description == "Fixture sRGB"


# ----------------------------------------------------------------------
# sRGB equivalence
# ----------------------------------------------------------------------


def test_an_srgb_icc_profile_is_equivalent_and_a_p3_one_is_not():
    """Decided by transform: neither fixture is named "sRGB IEC61966-2.1",
    and the P3 one is not the built-in sRGB, so a name match or a
    byte-equality test would answer both wrongly."""
    assert cp.is_srgb_equivalent(ColorProfile(icc=SRGB_ICC))
    assert not cp.is_srgb_equivalent(ColorProfile(icc=P3_ICC))


def test_a_p3_profile_named_srgb_is_still_not_equivalent():
    """The name is a label any writer can get wrong; the transform is not."""
    mislabelled = icc_fixture.matrix_shaper_profile(
        icc_fixture.P3_PRIMARIES, description="sRGB IEC61966-2.1"
    )
    assert not cp.is_srgb_equivalent(
        ColorProfile(icc=mislabelled, icc_name="sRGB IEC61966-2.1")
    )


def test_untagged_is_srgb():
    assert cp.is_srgb_equivalent(None)


@pytest.mark.parametrize(
    "profile, equivalent",
    [
        (ColorProfile(srgb_intent=0), True),
        (ColorProfile(srgb_intent=0, gamma=45455), True),
        (ColorProfile(gamma=45455), True),
        (ColorProfile(gamma=45454), True),
        (ColorProfile(gamma=55555), False),
        (ColorProfile(gamma=45455, chrm=SRGB_CHRM), False),
        (ColorProfile(chrm=SRGB_CHRM), False),
        # iCCP wins over sRGB, so a P3 iCCP beside an sRGB chunk is P3.
        (ColorProfile(icc=P3_ICC, iccp_payload=iccp(P3_ICC), srgb_intent=0), False),
        # A shape real files have: an sRGB iCCP beside gAMA and cHRM.
        (
            ColorProfile(
                icc=SRGB_ICC, iccp_payload=iccp(SRGB_ICC), gamma=45454, chrm=SRGB_CHRM
            ),
            True,
        ),
    ],
)
def test_png_chunk_precedence_decides_equivalence(profile, equivalent):
    assert cp.is_srgb_equivalent(profile) is equivalent


@pytest.mark.parametrize(
    "profile, description",
    [
        (ColorProfile(srgb_intent=0, gamma=45455), "sRGB"),
        (ColorProfile(gamma=55555), "gamma 1.8"),
        (ColorProfile(gamma=45455, chrm=SRGB_CHRM), "gamma 2.2 with custom primaries"),
        (ColorProfile(chrm=SRGB_CHRM), "custom primaries"),
        (ColorProfile(icc=P3_ICC, iccp_payload=iccp(P3_ICC), srgb_intent=0), "Display P3"),
        (ColorProfile(iccp_payload=b"name\x00\x00not zlib"), "unreadable profile"),
    ],
)
def test_the_description_answers_from_the_winning_facts(profile, description):
    assert profile.description == description


def test_a_greyscale_profile_with_srgbs_curve_is_equivalent():
    assert cp.is_srgb_equivalent(ColorProfile(icc=GREY_ICC))
    gamma_18 = icc_fixture.grey_profile(para=(1.8, 1.0, 0.0, 0.0, 0.0))
    assert not cp.is_srgb_equivalent(ColorProfile(icc=gamma_18))


def test_equivalence_is_memoised_on_the_profile_bytes(monkeypatch):
    cp._icc_is_srgb.cache_clear()
    built = []
    real = cp._apply
    monkeypatch.setattr(cp, "_apply", lambda icc, rgb: built.append(1) or real(icc, rgb))
    for _ in range(3):
        cp.is_srgb_equivalent(ColorProfile(icc=P3_ICC))
    assert len(built) == 1


# ----------------------------------------------------------------------
# Reading facts from PNG chunks and embedded profiles
# ----------------------------------------------------------------------


def test_png_chunks_keep_every_fact_including_the_losing_ones():
    payload = iccp(P3_ICC, b"Display P3")
    ancillary = (
        ("iCCP", payload),
        ("sRGB", b"\x00"),
        ("gAMA", struct.pack(">I", 45455)),
        ("cHRM", SRGB_CHRM),
        ("pHYs", bytes(9)),
    )
    profile, warnings = cp.profile_from_png_chunks(ancillary, greyscale=False)
    assert profile == ColorProfile(
        icc=P3_ICC,
        icc_name="Display P3",
        iccp_payload=payload,
        srgb_intent=0,
        gamma=45455,
        chrm=SRGB_CHRM,
    )
    assert warnings == [cp.TAGGED_WARNING.format(description="Display P3")]


def test_no_colour_chunk_is_untagged_and_says_nothing():
    assert cp.profile_from_png_chunks((("pHYs", bytes(9)),), greyscale=False) == (None, [])


def test_an_srgb_tagged_png_says_nothing():
    ancillary = (("sRGB", b"\x00"), ("gAMA", struct.pack(">I", 45455)))
    profile, warnings = cp.profile_from_png_chunks(ancillary, greyscale=False)
    assert profile == ColorProfile(srgb_intent=0, gamma=45455)
    assert warnings == []


def test_a_malformed_iccp_keeps_its_payload_and_warns():
    payload = b"Broken\x00\x00this is not a zlib stream"
    profile, warnings = cp.profile_from_png_chunks((("iCCP", payload),), greyscale=False)
    assert profile.iccp_payload == payload
    assert profile.icc is None
    assert profile.icc_name == "Broken"
    assert not profile.readable
    assert profile.description == "unreadable profile"
    assert not cp.is_srgb_equivalent(profile)
    assert warnings == [cp.UNREADABLE_WARNING]


def test_an_iccp_inflating_past_the_cap_is_unreadable_not_allocated(monkeypatch):
    monkeypatch.setattr(cp, "MAX_ICC_BYTES", 1024)
    payload = b"big\x00\x00" + zlib.compress(bytes(4096))
    name, icc = cp.parse_iccp(payload)
    assert (name, icc) == ("big", None)


def test_a_greyscale_profile_is_kept_only_for_a_greyscale_image():
    ancillary = (("iCCP", iccp(GREY_ICC)),)
    kept, warnings = cp.profile_from_png_chunks(ancillary, greyscale=True)
    assert kept.icc == GREY_ICC
    assert warnings == []
    dropped, warnings = cp.profile_from_png_chunks(ancillary, greyscale=False)
    assert dropped is None
    assert warnings == [cp.NOT_KEPT_WARNING.format(space="greyscale")]


def test_a_dropped_iccp_leaves_the_chunks_below_it_in_charge():
    ancillary = (("iCCP", iccp(CMYK_ICC)), ("sRGB", b"\x00"))
    profile, warnings = cp.profile_from_png_chunks(ancillary, greyscale=False)
    assert profile == ColorProfile(srgb_intent=0)
    assert warnings == [cp.NOT_KEPT_WARNING.format(space="CMYK")]


def test_an_embedded_cmyk_profile_is_not_kept_and_says_so():
    profile, warnings = cp.profile_from_icc(CMYK_ICC, greyscale=False)
    assert profile is None
    assert warnings == [cp.NOT_KEPT_WARNING.format(space="CMYK")]


def test_an_embedded_rgb_profile_is_kept_verbatim():
    assert cp.profile_from_icc(SRGB_ICC, greyscale=False) == (
        ColorProfile(icc=SRGB_ICC),
        [],
    )
    profile, warnings = cp.profile_from_icc(P3_ICC, greyscale=False)
    assert profile == ColorProfile(icc=P3_ICC)
    assert warnings == [cp.TAGGED_WARNING.format(description="Display P3")]
    assert cp.profile_from_icc(b"", greyscale=False) == (None, [])
    assert cp.profile_from_icc(None, greyscale=False) == (None, [])


def test_the_chunk_types_are_the_ones_a_colour_space_change_invalidates():
    assert set(cp.COLOR_CHUNK_TYPES) == set(INVALIDATED_BY["colour space change"])


def test_a_profile_charges_its_bytes_to_the_history_budget():
    profile = ColorProfile(icc=P3_ICC, iccp_payload=iccp(P3_ICC), chrm=SRGB_CHRM)
    assert profile.nbytes == len(P3_ICC) + len(iccp(P3_ICC)) + 32
    assert ColorProfile(gamma=45455).nbytes == 0


# ----------------------------------------------------------------------
# Conversion to sRGB
# ----------------------------------------------------------------------


def test_a_p3_colour_converts_to_the_measured_srgb_value_with_alpha_untouched():
    """(200, 120, 80) in Display P3 is (213, 115, 70) in sRGB: measured
    against a real Display P3 profile with LittleCMS 2.19. Alpha covers 0,
    a partial value and 255, so a transform that touched it would show."""
    rgba = np.array(
        [[[200, 120, 80, 255], [200, 120, 80, 0], [200, 120, 80, 77], [0, 0, 0, 3]]],
        dtype=np.uint8,
    )
    out = cp.to_srgb(rgba, ColorProfile(icc=P3_ICC))
    assert np.abs(out[0, 0, :3].astype(int) - (213, 115, 70)).max() <= 1
    assert out[0, 3, :3].tolist() == [0, 0, 0]
    assert out[:, :, 3].tobytes() == rgba[:, :, 3].tobytes()
    assert rgba[0, 0, :3].tolist() == [200, 120, 80], "the input was written to"


def test_an_srgb_profile_converts_to_the_same_numbers():
    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
    out = cp.to_srgb(rgba, ColorProfile(icc=SRGB_ICC))
    assert np.abs(out.astype(int) - rgba.astype(int)).max() <= cp.EQUIVALENCE_TOLERANCE
    assert np.array_equal(cp.to_srgb(rgba, None), rgba)
    assert np.array_equal(cp.to_srgb(rgba, ColorProfile(srgb_intent=0)), rgba)


def test_a_greyscale_profile_converts_each_channel_through_its_curve():
    """A grey profile has no primaries, only a tone curve, so it is applied
    per channel: a colour painted after load keeps its hue, and a mid-grey
    under gamma 1.8 comes out lighter in sRGB."""
    gamma_18 = ColorProfile(icc=icc_fixture.grey_profile(para=(1.8, 1.0, 0.0, 0.0, 0.0)))
    rgba = np.array([[[128, 128, 128, 77], [200, 100, 50, 255]]], dtype=np.uint8)
    out = cp.to_srgb(rgba, gamma_18)
    grey, colour = out[0, 0], out[0, 1]
    assert grey[0] == grey[1] == grey[2] > 128 + 10
    assert colour[0] > colour[1] > colour[2]
    assert out[:, :, 3].tobytes() == rgba[:, :, 3].tobytes()


def test_a_palette_converts_entry_by_entry_keeping_alpha_and_trns_length():
    """Transparent index at 5, not 0. Two distinct P3 greens clip to the same
    sRGB green: the entries collide and nothing else about them changes."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[1] = (200, 120, 80, 255)
    entries[2] = (0, 255, 0, 255)
    entries[3] = (0, 255, 8, 255)
    entries[5] = (40, 50, 60, 0)
    palette = Palette(entries=entries, trns_length=6)

    converted = cp.palette_to_srgb(palette, ColorProfile(icc=P3_ICC))

    assert converted.trns_length == 6
    assert converted.entries[:, 3].tolist() == entries[:, 3].tolist()
    assert converted.transparent_index == 5
    assert np.abs(converted.entries[1, :3].astype(int) - (213, 115, 70)).max() <= 1
    assert converted.entries[2].tolist() == converted.entries[3].tolist()
    assert entries[2].tolist() != entries[3].tolist()


@pytest.mark.parametrize(
    "profile, reason",
    [
        (ColorProfile(iccp_payload=b"x\x00\x00garbage"), cp.CANNOT_CONVERT_UNREADABLE),
        (ColorProfile(gamma=55555), cp.CANNOT_CONVERT_CHUNKS_ONLY),
        (ColorProfile(icc=b"not an ICC profile at all"), cp.CANNOT_CONVERT_UNREADABLE),
        # A well-formed header LittleCMS opens and cannot convert from.
        (
            ColorProfile(icc=icc_fixture.header_only_profile(b"RGB ")),
            cp.CANNOT_CONVERT_UNREADABLE,
        ),
    ],
)
def test_a_conversion_that_cannot_run_is_refused_with_its_reason(profile, reason):
    assert cp.conversion_refusal(profile) == reason
    if reason == cp.CANNOT_CONVERT_UNREADABLE:
        assert cp.load_warning(profile) == cp.UNREADABLE_WARNING
    with pytest.raises(cp.ProfileConversionRefused, match="cannot"):
        cp.to_srgb(np.zeros((1, 1, 4), dtype=np.uint8), profile)


# ----------------------------------------------------------------------
# A Pillow built without LittleCMS
# ----------------------------------------------------------------------


@pytest.fixture
def no_littlecms(monkeypatch):
    monkeypatch.setattr(cp, "lcms_available", lambda: False)
    cp._icc_readable.cache_clear()
    yield
    cp._icc_readable.cache_clear()


@pytest.mark.usefixtures("no_littlecms")
def test_without_littlecms_equivalence_falls_back_to_the_description():
    assert cp.is_srgb_equivalent(ColorProfile(icc=SRGB_ICC))
    assert not cp.is_srgb_equivalent(ColorProfile(icc=P3_ICC))
    assert cp.is_srgb_equivalent(ColorProfile(srgb_intent=0))


@pytest.mark.usefixtures("no_littlecms")
def test_without_littlecms_a_file_still_opens_and_conversion_says_why():
    profile, warnings = cp.profile_from_icc(P3_ICC, greyscale=False)
    assert profile == ColorProfile(icc=P3_ICC)
    assert warnings == [cp.TAGGED_WARNING.format(description="Display P3")]
    assert cp.conversion_refusal(profile) == cp.NO_LITTLECMS
    with pytest.raises(cp.ProfileConversionRefused):
        cp.to_srgb(np.zeros((1, 1, 4), dtype=np.uint8), profile)
