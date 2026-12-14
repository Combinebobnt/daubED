"""The Load Stock Set menu's data: Qt-free, so it runs headless.

The expected values are written out again here, in the approved review form
(six-digit opaque RGB, `T` for clear black), rather than read from the module:
a table compared against itself would prove nothing about a mistyped swatch.
"""

import pytest

from daubed.core.favourites import STARTER_COLOURS, FavouriteColours
from daubed.core.stock_favourites import STOCK_SETS, stock_set

BY_KEY = {s.key: s for s in STOCK_SETS}

ORDER = (
    "starter",
    "huewheel32",
    "classic32",
    "db32",
    "catacomb_masonry",
    "woodland_floor",
    "paper_conservatory",
    "phosphor_circuit",
    "marker_caps",
    "frozen_dusk",
    "saltmarsh_tideland",
    "cutout_parliament",
    "orchid_furnace",
    "safety_signs",
    "harlequin_inks",
    "starter48_soft_natural",
)

CLEAR_LAST = {"woodland_floor", "phosphor_circuit", "frozen_dusk", "orchid_furnace"}


def _parse(text):
    out = []
    for code in text.split():
        code = "00000000" if code == "T" else code
        code = code + "ff" if len(code) == 6 else code
        out.append(tuple(bytes.fromhex(code)))
    return tuple(out)


EXPECTED = {
    "huewheel32": _parse("""
        ffffff d4d4d4 aaaaaa 7f7f7f ff0000 ff7f00 ffff00 7fff00 00ff00 00ff7f 00ffff 007fff 0000ff 7f00ff ff00ff ff007f
        000000 2a2a2a 555555 T 7f0000 7f3f00 7f7f00 3f7f00 007f00 007f3f 007f7f 003f7f 00007f 3f007f 7f007f 7f003f
    """),
    "classic32": _parse("""
        ff0000 ff8000 ffff00 00ff00 00ffff 0000ff 8000ff ff00ff ff8080 ffc080 ffff80 80ff80 80ffff 8080ff c080ff ff80ff
        800000 804000 808000 008000 008080 000080 400080 800080 000000 242424 494949 6d6d6d 929292 b6b6b6 dbdbdb ffffff
    """),
    "db32": _parse("""
        000000 222034 45283c 663931 8f563b df7126 d9a066 eec39a fbf236 99e550 6abe30 37946e 4b692f 524b24 323c39 3f3f74
        306082 5b6ee1 639bff 5fcde4 cbdbfc ffffff 9badb7 847e87 696a6a 595652 76428a ac3232 d95763 d77bba 8f974a 8a6f30
    """),
    "catacomb_masonry": _parse("""
        000000 202730 394957 667d88 321b38 61365f 925d8a c496ba 291f1b 514039 80685a b19a83 4b4942 77756a aaa89a ffffff
        171b19 35413a 596b5c 91a08a 29251c 554a30 89754a c0a46d 352321 653b32 9c6250 d19676 45413c 716c60 a29a89 dad0b7
    """),
    "woodland_floor": _parse("""
        000000 253324 465d3a 698153 142a25 28513d 4d7953 86a679 28301b 50632d 819449 bcc17b 2f251b 5c4930 927252 c7a47b
        211b20 4a3740 795966 b38a8a 33251c 68462c a87042 daa66c 182c4c 2f5784 578ac0 a1c5e0 7d7955 b9b18a ffffff T
    """),
    "paper_conservatory": _parse("""
        000000 293632 52685a 829783 bcc9ad edf1d9 ffffff d8d1ba 4a303b 784f5e a77b84 d3a9a6 e8c8ba f2ddd0 b5c3c0 6d8a89
        332e27 625044 967a60 c6a683 e5cba5 f4e4c5 5b4b25 8e773b bca358 dccb84 303e55 526b80 829eab b9ced0 825842 d49a69
    """),
    "phosphor_circuit": _parse("""
        000000 19152c 302b4c 585578 9093ab ced3de ffffff 102b38 125166 168599 32c6cc 9af1dd 15342f 216f52 51b96b 91e399
        121c40 243c85 396bd0 67a9f2 b1dbfa 35163c 70316d b84e9d f08ed4 462327 914135 db6a3d ffae62 a08727 f2d657 T
    """),
    "marker_caps": _parse("""
        000000 571725 71351b 62501a 1c4f3c 144251 292d68 5b275e 51535e bd3044 d85e24 bd941d 178868 167c9d 494bd3 a343a5
        c4c7d1 ff5a69 ff993c ffdd49 43d893 35ccea 8387ff e973df ffffff ffc1c9 ffd2a1 fff2ac b6f5cd b6f2fc cbd1ff f5bcf2
    """),
    "frozen_dusk": _parse("""
        000000 202b40 405772 728bad 18293a 304d68 567b96 91b1c3 503b1e 8a6a31 c8a44d f4dd91 3d344d 695a79 9a8ca3 d0c4ca
        252631 484a5e 76798c b0b2bd 303c40 596c70 90a5a2 d1dfd5 493941 805a63 ba858a e5b9b4 493c37 806a5d b9a494 e7d8c8
        1c3441 356171 6093a0 a5cdd0 313a57 59698f 8a9fc1 c4d5e6 4f4557 807587 b3a9b9 ded5de 89999e bdcfd0 ffffff T
    """),
    "saltmarsh_tideland": _parse("""
        000000 222b27 414d3c 6c7754 192d2c 315552 5b8178 96aba0 263728 4a6339 788e50 b0b981 332d20 62563a 93835a c6b68b
        2a2521 51443a 816b58 b59c80 303a38 5c706b 91a49a c6d1be 44382d 77604a aa896a d6b796 484542 77736a aba69a ddd7c8
        45202a 81383d b75550 df8e7c 403b26 716b3f a39d65 d0c995 273c42 496771 77949a b6cbca 66594d 9a8979 cdbdab ffffff
    """),
    "cutout_parliament": _parse("""
        000000 292631 55515b 898389 c0b9b2 e8ded0 ffffff f1c6a4 c53f35 ec6942 f79b59 ffd08a 73262b a52c48 d95669 f49a91
        142e46 20547a 297e9c 54b4bb a4dad1 163f37 277359 4baa70 90d397 d4eaaf 4a3420 856022 c69328 ecc44a f7e48b fff3bd
        35294d 63447a 9970a8 cba5ce ecd3db 4b2539 81415c b9697c dea3a8 583e38 916458 c79077 e8bea3 343c27 6e7840 adb66b
    """),
    "orchid_furnace": _parse("""
        000000 21172c 3b2748 604067 8b6088 b88baa deb9c8 f5dedc ffffff 38202e 663044 9e4659 d46770 f49a91 ffd1b5 ffe5d1
        291b43 472c70 6946a0 916bcc b99be4 dccaf2 231f53 34358c 4a58c0 7086e5 a4b8f4 d4e0fa 3f254d 73406e b26493 e799b5
        41281e 71432a a86738 dd974e f8c477 ffe5b1 263a32 40634a 699360 a3be83 d5dcad 1f4147 32707a 5aa5aa a1d3cd T
    """),
    "safety_signs": _parse("""
        000000 192027 263548 56191d 60253c 5d300e 665011 605d10 3a5611 1d4c2c 0c4947 0e4762 182e66 2c1e62 472457 4d2139
        777777 55606d 56779a bb292d d43e65 e7721f deab1f cbc22b 87b025 27a65a 159b94 1195c2 385cd0 6348cf 8e4fbc ba3f80
        ffffff d3d9df c7def2 ff8279 ff9fae ffbd70 ffdd71 f5ed86 d4ef7b a3edb2 8de7d6 8fdfff 9eb5ff bdb0ff dab5f0 f6aeda
    """),
    "harlequin_inks": _parse("""
        000000 361c35 61244d 933257 c1455e ea626b ff8f8a ffc4b1 142f2a 1b5142 207459 32946f 58b287 84cba2 b2e2ba def2cd
        1a173b 29265e 39358a 5050b8 666edf 8198f5 b4c4ff e1e7ff 3d2c15 65461b 8b6320 b68727 dbaa3b f3c85d ffe38e fff4c0
        242333 40344e 5f496a 7f6188 a07da8 c49cc8 e0b9df f6def2 103435 155452 187773 269898 45b9b9 71d2d0 a7e7e1 ffffff
    """),
}

SOFT_NATURAL_ROW = _parse(
    "a84e55 d8bc56 8c6aa7 205c50 539269 b5c97f 4076aa b6d4e8 "
    "ff6666 ffae5c fff06b 66e662 65dddd 7075ef ac70f1 e575dd"
)

LENGTHS = {key: 48 if key in {
    "frozen_dusk", "saltmarsh_tideland", "cutout_parliament", "orchid_furnace",
    "safety_signs", "harlequin_inks", "starter48_soft_natural",
} else 32 for key in ORDER}


def test_the_sets_are_in_the_decided_order_with_unique_keys_and_names():
    assert tuple(s.key for s in STOCK_SETS) == ORDER
    assert len({s.name for s in STOCK_SETS}) == len(STOCK_SETS)
    assert all(s.tip and s.tip.endswith(".") for s in STOCK_SETS)


def test_every_set_loads_as_favourites_whole_and_in_order():
    """Dedupe must not drop a colour: a repeat would silently shorten a set."""
    assert sorted(LENGTHS.values()) == [32] * 9 + [48] * 7
    for stock in STOCK_SETS:
        favourites = stock.favourites()
        assert isinstance(favourites, FavouriteColours)
        assert favourites.colours == stock.colours, stock.key
        assert len(stock.colours) == LENGTHS[stock.key], stock.key


def test_starter_is_the_first_run_set_itself():
    """By reference, so a later change to the starters carries over."""
    assert BY_KEY["starter"].colours is STARTER_COLOURS


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_each_fixed_set_holds_exactly_the_approved_colours(key):
    assert BY_KEY[key].colours == EXPECTED[key]


def test_soft_and_natural_is_starter_plus_its_approved_third_row():
    colours = BY_KEY["starter48_soft_natural"].colours
    assert colours[:32] == STARTER_COLOURS
    assert colours[7] == (0, 0, 0, 0)
    assert colours[32:] == SOFT_NATURAL_ROW


def test_clear_swatches_sit_where_each_set_was_designed_to_put_them():
    """Opaque black and clear black are two colours; each set starting
    with opaque black still has room for clear black last."""
    for key in ORDER:
        if key in {"starter", "starter48_soft_natural"}:
            continue
        colours = BY_KEY[key].colours
        clear = [i for i, c in enumerate(colours) if c[3] == 0]
        partial = [c for c in colours if 0 < c[3] < 255]
        assert partial == [], key
        if key == "huewheel32":
            assert clear == [19], key
        elif key in CLEAR_LAST:
            assert clear == [len(colours) - 1] and colours[-1] == (0, 0, 0, 0), key
        else:
            assert clear == [], key


def test_stock_set_looks_a_key_up_and_answers_none_for_a_stranger():
    assert stock_set("db32") is BY_KEY["db32"]
    assert stock_set("nope") is None
