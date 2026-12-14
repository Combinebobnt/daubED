"""Built-in favourites sets, offered by the favourites strip's Load Stock Set menu.

Each set is a starting point the user loads in place of the current strip,
the same way a palette file loads through Load Favourites. Starter is the
first-run collection itself, referenced rather than copied, so it is also the
way back to the colours daubED starts with.

The sets are Python constants rather than bundled palette files: a constant
needs no packaging entry and no file-read failure path, and loads in the
headless suite with no resource lookup.

DawnBringer 32 is the 32-colour palette by the pixel artist DawnBringer. Every
other set was drawn up for this program.
"""

from __future__ import annotations

from dataclasses import dataclass

from daubed.core.favourites import STARTER_COLOURS, FavouriteColours

RGBA = tuple[int, int, int, int]


def _colours(text: str) -> tuple[RGBA, ...]:
    """Space-separated `rrggbb` (opaque) or `rrggbbaa` codes, in order."""
    out = []
    for code in text.split():
        if len(code) == 6:
            code += "ff"
        if len(code) != 8:
            raise ValueError(f"not a colour code: {code!r}")
        out.append(tuple(int(code[i : i + 2], 16) for i in (0, 2, 4, 6)))
    return tuple(out)


@dataclass(frozen=True)
class StockSet:
    """One entry of the Load Stock Set menu."""

    key: str
    name: str
    tip: str
    colours: tuple[RGBA, ...]

    def favourites(self) -> FavouriteColours:
        return FavouriteColours.deduplicated(self.colours)


# Strip order throughout: each quoted line is half of one 16-wide row.
_HUE_WHEEL_32 = _colours(
    "ffffffff d4d4d4ff aaaaaaff 7f7f7fff "
    "ff0000ff ff7f00ff ffff00ff 7fff00ff 00ff00ff 00ff7fff "
    "00ffffff 007fffff 0000ffff 7f00ffff ff00ffff ff007fff "
    "000000ff 2a2a2aff 555555ff 00000000 "
    "7f0000ff 7f3f00ff 7f7f00ff 3f7f00ff 007f00ff 007f3fff "
    "007f7fff 003f7fff 00007fff 3f007fff 7f007fff 7f003fff"
)

_CLASSIC_32 = _colours(
    "ff0000 ff8000 ffff00 00ff00 00ffff 0000ff 8000ff ff00ff "
    "ff8080 ffc080 ffff80 80ff80 80ffff 8080ff c080ff ff80ff "
    "800000 804000 808000 008000 008080 000080 400080 800080 "
    "000000 242424 494949 6d6d6d 929292 b6b6b6 dbdbdb ffffff"
)

_DAWNBRINGER_32 = _colours(
    "000000 222034 45283c 663931 8f563b df7126 d9a066 eec39a "
    "fbf236 99e550 6abe30 37946e 4b692f 524b24 323c39 3f3f74 "
    "306082 5b6ee1 639bff 5fcde4 cbdbfc ffffff 9badb7 847e87 "
    "696a6a 595652 76428a ac3232 d95763 d77bba 8f974a 8a6f30"
)

_CATACOMB_MASONRY = _colours(
    "000000 202730 394957 667d88 321b38 61365f 925d8a c496ba "
    "291f1b 514039 80685a b19a83 4b4942 77756a aaa89a ffffff "
    "171b19 35413a 596b5c 91a08a 29251c 554a30 89754a c0a46d "
    "352321 653b32 9c6250 d19676 45413c 716c60 a29a89 dad0b7"
)

_WOODLAND_FLOOR = _colours(
    "000000ff 253324ff 465d3aff 698153ff 142a25ff 28513dff 4d7953ff 86a679ff "
    "28301bff 50632dff 819449ff bcc17bff 2f251bff 5c4930ff 927252ff c7a47bff "
    "211b20ff 4a3740ff 795966ff b38a8aff 33251cff 68462cff a87042ff daa66cff "
    "182c4cff 2f5784ff 578ac0ff a1c5e0ff 7d7955ff b9b18aff ffffffff 00000000"
)

_PAPER_CONSERVATORY = _colours(
    "000000 293632 52685a 829783 bcc9ad edf1d9 ffffff d8d1ba "
    "4a303b 784f5e a77b84 d3a9a6 e8c8ba f2ddd0 b5c3c0 6d8a89 "
    "332e27 625044 967a60 c6a683 e5cba5 f4e4c5 5b4b25 8e773b "
    "bca358 dccb84 303e55 526b80 829eab b9ced0 825842 d49a69"
)

_PHOSPHOR_CIRCUIT = _colours(
    "000000ff 19152cff 302b4cff 585578ff 9093abff ced3deff ffffffff 102b38ff "
    "125166ff 168599ff 32c6ccff 9af1ddff 15342fff 216f52ff 51b96bff 91e399ff "
    "121c40ff 243c85ff 396bd0ff 67a9f2ff b1dbfaff 35163cff 70316dff b84e9dff "
    "f08ed4ff 462327ff 914135ff db6a3dff ffae62ff a08727ff f2d657ff 00000000"
)

_MARKER_CAPS = _colours(
    "000000 571725 71351b 62501a 1c4f3c 144251 292d68 5b275e "
    "51535e bd3044 d85e24 bd941d 178868 167c9d 494bd3 a343a5 "
    "c4c7d1 ff5a69 ff993c ffdd49 43d893 35ccea 8387ff e973df "
    "ffffff ffc1c9 ffd2a1 fff2ac b6f5cd b6f2fc cbd1ff f5bcf2"
)

_FROZEN_DUSK = _colours(
    "000000ff 202b40ff 405772ff 728badff 18293aff 304d68ff 567b96ff 91b1c3ff "
    "503b1eff 8a6a31ff c8a44dff f4dd91ff 3d344dff 695a79ff 9a8ca3ff d0c4caff "
    "252631ff 484a5eff 76798cff b0b2bdff 303c40ff 596c70ff 90a5a2ff d1dfd5ff "
    "493941ff 805a63ff ba858aff e5b9b4ff 493c37ff 806a5dff b9a494ff e7d8c8ff "
    "1c3441ff 356171ff 6093a0ff a5cdd0ff 313a57ff 59698fff 8a9fc1ff c4d5e6ff "
    "4f4557ff 807587ff b3a9b9ff ded5deff 89999eff bdcfd0ff ffffffff 00000000"
)

_SALTMARSH_TIDELAND = _colours(
    "000000 222b27 414d3c 6c7754 192d2c 315552 5b8178 96aba0 "
    "263728 4a6339 788e50 b0b981 332d20 62563a 93835a c6b68b "
    "2a2521 51443a 816b58 b59c80 303a38 5c706b 91a49a c6d1be "
    "44382d 77604a aa896a d6b796 484542 77736a aba69a ddd7c8 "
    "45202a 81383d b75550 df8e7c 403b26 716b3f a39d65 d0c995 "
    "273c42 496771 77949a b6cbca 66594d 9a8979 cdbdab ffffff"
)

_CUTOUT_PARLIAMENT = _colours(
    "000000 292631 55515b 898389 c0b9b2 e8ded0 ffffff f1c6a4 "
    "c53f35 ec6942 f79b59 ffd08a 73262b a52c48 d95669 f49a91 "
    "142e46 20547a 297e9c 54b4bb a4dad1 163f37 277359 4baa70 "
    "90d397 d4eaaf 4a3420 856022 c69328 ecc44a f7e48b fff3bd "
    "35294d 63447a 9970a8 cba5ce ecd3db 4b2539 81415c b9697c "
    "dea3a8 583e38 916458 c79077 e8bea3 343c27 6e7840 adb66b"
)

_ORCHID_FURNACE = _colours(
    "000000ff 21172cff 3b2748ff 604067ff 8b6088ff b88baaff deb9c8ff f5dedcff "
    "ffffffff 38202eff 663044ff 9e4659ff d46770ff f49a91ff ffd1b5ff ffe5d1ff "
    "291b43ff 472c70ff 6946a0ff 916bccff b99be4ff dccaf2ff 231f53ff 34358cff "
    "4a58c0ff 7086e5ff a4b8f4ff d4e0faff 3f254dff 73406eff b26493ff e799b5ff "
    "41281eff 71432aff a86738ff dd974eff f8c477ff ffe5b1ff 263a32ff 40634aff "
    "699360ff a3be83ff d5dcadff 1f4147ff 32707aff 5aa5aaff a1d3cdff 00000000"
)

_SAFETY_SIGNS = _colours(
    "000000 192027 263548 56191d 60253c 5d300e 665011 605d10 "
    "3a5611 1d4c2c 0c4947 0e4762 182e66 2c1e62 472457 4d2139 "
    "777777 55606d 56779a bb292d d43e65 e7721f deab1f cbc22b "
    "87b025 27a65a 159b94 1195c2 385cd0 6348cf 8e4fbc ba3f80 "
    "ffffff d3d9df c7def2 ff8279 ff9fae ffbd70 ffdd71 f5ed86 "
    "d4ef7b a3edb2 8de7d6 8fdfff 9eb5ff bdb0ff dab5f0 f6aeda"
)

_HARLEQUIN_INKS = _colours(
    "000000 361c35 61244d 933257 c1455e ea626b ff8f8a ffc4b1 "
    "142f2a 1b5142 207459 32946f 58b287 84cba2 b2e2ba def2cd "
    "1a173b 29265e 39358a 5050b8 666edf 8198f5 b4c4ff e1e7ff "
    "3d2c15 65461b 8b6320 b68727 dbaa3b f3c85d ffe38e fff4c0 "
    "242333 40344e 5f496a 7f6188 a07da8 c49cc8 e0b9df f6def2 "
    "103435 155452 187773 269898 45b9b9 71d2d0 a7e7e1 ffffff"
)

# A third row under Starter: muted accents on the left, soft hues on the right
# lined up beneath Starter's bright and half-bright hues.
_SOFT_NATURAL_ROW = _colours(
    "a84e55 d8bc56 8c6aa7 205c50 539269 b5c97f 4076aa b6d4e8 "
    "ff6666 ffae5c fff06b 66e662 65dddd 7075ef ac70f1 e575dd"
)

STOCK_SETS: tuple[StockSet, ...] = (
    StockSet("starter", "Starter", "The colours daubED starts with.", STARTER_COLOURS),
    StockSet(
        "huewheel32",
        "Hue Wheel 32",
        "Twelve hues around the colour wheel, bright and half as bright.",
        _HUE_WHEEL_32,
    ),
    StockSet(
        "classic32",
        "Classic 32",
        "Eight hues in vivid, light and dark, and a grey ramp.",
        _CLASSIC_32,
    ),
    StockSet(
        "db32",
        "DawnBringer 32",
        "DawnBringer's 32-colour palette for pixel art.",
        _DAWNBRINGER_32,
    ),
    StockSet(
        "catacomb_masonry",
        "Catacomb Masonry",
        "Slate and mortar with plum, copper and bronze.",
        _CATACOMB_MASONRY,
    ),
    StockSet(
        "woodland_floor",
        "Woodland Floor",
        "Foliage, bark and moss, with a denim-to-sky ramp.",
        _WOODLAND_FLOOR,
    ),
    StockSet(
        "paper_conservatory",
        "Paper Conservatory",
        "Botanical print inks, warm paper and clay.",
        _PAPER_CONSERVATORY,
    ),
    StockSet(
        "phosphor_circuit",
        "Phosphor Circuit",
        "Cold electronics, phosphors and warning lights.",
        _PHOSPHOR_CIRCUIT,
    ),
    StockSet(
        "marker_caps",
        "Marker Caps",
        "Eight colour families, each with four values.",
        _MARKER_CAPS,
    ),
    StockSet(
        "frozen_dusk",
        "Frozen Dusk",
        "Glacial blues, violet shadows and winter gold.",
        _FROZEN_DUSK,
    ),
    StockSet(
        "saltmarsh_tideland",
        "Saltmarsh & Tideland",
        "Reed greens, weathered wood and brick reds.",
        _SALTMARSH_TIDELAND,
    ),
    StockSet(
        "cutout_parliament",
        "Cutout Parliament",
        "Poster inks, paper stock and silhouette shades.",
        _CUTOUT_PARLIAMENT,
    ),
    StockSet(
        "orchid_furnace",
        "Orchid Furnace",
        "Violet and coral with cool green and cyan accents.",
        _ORCHID_FURNACE,
    ),
    StockSet(
        "safety_signs",
        "Safety Signs",
        "Deep, signal and light colours, aligned by column.",
        _SAFETY_SIGNS,
    ),
    StockSet(
        "harlequin_inks",
        "Harlequin Inks",
        "Six long ramps in three deliberately clashing pairs.",
        _HARLEQUIN_INKS,
    ),
    StockSet(
        "starter48_soft_natural",
        "Starter 48: Soft & Natural",
        "Starter with a third row of muted accents and soft hues.",
        STARTER_COLOURS + _SOFT_NATURAL_ROW,
    ),
)


def stock_set(key: str) -> StockSet | None:
    """The stock set with `key`, or None."""
    for entry in STOCK_SETS:
        if entry.key == key:
            return entry
    return None


__all__ = ["STOCK_SETS", "StockSet", "stock_set"]
