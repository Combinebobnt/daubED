"""The slider rule: which number fields carry a slider, and the float slider.

`slider_expected` is the rule; the registry walk holds every effect and
selection-command field to it, so a new effect gets a slider by default or
names its exemption below with a reason.
"""

from __future__ import annotations

from fnmatch import fnmatchcase

import pytest

from daubed.core import brightmap
from daubed.core.options import (
    SLIDER_MAX_SPAN,
    FloatOption,
    IndexOption,
    IntOption,
    slider_expected,
)
from daubed.ops import OPERATIONS, displace, style_transfer, texture_synthesis
from daubed.ops.macro_commands import MACRO_COMMANDS

#: (owner, option-name pattern) -> why the field departs from the rule.
EXEMPT = {
    ("channel_mixer", "*"): "a 4x4 matrix grid: sixteen sliders would not fit it",
    ("levels", "*"): "edited on the histogram's markers; gamma keeps its own box",
    ("threshold", "cutoff"): "dragged on the histogram's cutoff marker",
    ("hue_saturation", "*_core_*"): "dragged on the hue range bar",
    ("hue_saturation", "*_falloff_*"): "dragged on the hue range bar",
    ("hue_saturation", "*_saturation_*"): "dragged on the saturation band bar",
    ("hue_saturation", "*_lightness_*"): "dragged on the lightness band bar",
    ("noise", "cell_min"): "one half of the Size range pair row; two sliders measured 697 px wide",
    ("noise", "cell_max"): "one half of the Size range pair row; two sliders measured 697 px wide",
    ("edit-select-palette-range", "first"): "a palette index typed as an IntOption",
    ("edit-select-palette-range", "last"): "a palette index typed as an IntOption",
}


def _number_fields():
    owners = [(key, cls().options_schema()) for key, cls in OPERATIONS.items()]
    owners += [(key, command.options or ()) for key, command in MACRO_COMMANDS.items()]
    # Not registry operations, so the walks above never reach these dialogs.
    owners.append(("style_transfer", style_transfer.OPTIONS))
    owners.append(("displace", displace.OPTIONS))
    owners.append(("texture_synthesis", texture_synthesis.OPTIONS))
    owners.append(("make_brightmap", brightmap.OPTIONS))
    for owner, schema in owners:
        for option in schema:
            if type(option) in (IntOption, FloatOption) and option.is_built:
                yield owner, option


def _exemption(owner, name):
    for (exempt_owner, pattern), _reason in EXEMPT.items():
        if owner == exempt_owner and fnmatchcase(name, pattern):
            return exempt_owner, pattern
    return None


def test_every_effect_number_field_follows_the_slider_rule():
    wrong = [
        f"{owner}.{option.name} (slider={option.slider}, rule says {slider_expected(option)})"
        for owner, option in _number_fields()
        if _exemption(owner, option.name) is None
        and option.slider != slider_expected(option)
    ]
    assert not wrong, (
        "these fields disagree with core/options.py's slider_expected; set slider= "
        "to match, or add an EXEMPT entry with its reason:\n" + "\n".join(wrong)
    )


def test_the_slider_rule_reaches_each_brightmap_field():
    """Control: omit the brightmap owner from the walk."""
    assert {option.name for owner, option in _number_fields() if owner == "make_brightmap"} == {
        "cutoff", "softness", "level",
    }


def test_every_exemption_still_matches_a_field():
    used = {_exemption(owner, option.name) for owner, option in _number_fields()}
    stale = [key for key in EXEMPT if key not in used]
    assert not stale, f"EXEMPT entries matching no field: {stale}"


def _int(minimum, maximum, **extra):
    return IntOption("amount", "Amount", minimum, maximum, minimum, **extra)


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        (_int(0, SLIDER_MAX_SPAN), True),
        (_int(0, SLIDER_MAX_SPAN + 1), False),
        (_int(-360, 360), True),
        (_int(-32768, 32767), False),
        (IntOption("seed", "Seed", 0, 99999, 0), True),
        (_int(0, 99999, randomize_on_open=True), True),
        (IndexOption("colour", "Colour", 0, 255, 0), False),
        (_int(0, 100, unbuilt_reason="not yet"), False),
        (FloatOption("gamma", "Gamma", -2.0, 2.0, 0.0), True),
        (FloatOption("wide", "Wide", 0.0, 1000.0, 0.0, decimals=4), False),
        (FloatOption("wavelength", "Wavelength", 2.0, 4096.0, 32.0, decimals=1), True),
    ],
)
def test_slider_expected(option, expected):
    assert slider_expected(option) is expected
