"""`io/pdn_gradient.py`: reading Paint.NET Gradient Mapping preset files.

Synthetic XML only, written to `tmp_path`. `plugin_get_color` is the
plugin's own `Gradient.GetColor`, ported in `tests/test_gradient_map.py`
(which carries its licence notice).
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.gradient_map import INTERP_LINEAR, build_ramp_rgba, validate_stops
from daubed.io import pdn_gradient
from daubed.io.pdn_gradient import MAX_BYTES, PdnGradientError, read_pdn_gradient
from tests.test_gradient_map import plugin_get_color

README_EXAMPLE = """<?xml version="1.0" encoding="utf-8"?>
<Gradient InputChannel="L" Offset="0" Wrap="true" LockAlpha="false">
  <Colors>
    <ColorBgra B="0" G="0" R="0" A="255" />
    <ColorBgra B="0" G="0" R="255" A="255" />
    <ColorBgra B="255" G="255" R="255" A="255" />
  </Colors>
  <Positions>
    <double>0</double>
    <double>0.75</double>
    <double>1</double>
  </Positions>
</Gradient>
"""

OLD_HEADER = (
    '<?xml version="1.0"?>\n<Gradient xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
)


def _colour(r, g, b, a=255):
    return f'<ColorBgra B="{b}" G="{g}" R="{r}" A="{a}" />'


def _xml(colours, positions=None, attributes="", header=None):
    head = header or f'<?xml version="1.0"?>\n<Gradient {attributes}>'
    body = "<Colors>" + "".join(_colour(*c) for c in colours) + "</Colors>"
    if positions is not None:
        body += "<Positions>" + "".join(f"<double>{p}</double>" for p in positions)
        body += "</Positions>"
    return f"{head}{body}</Gradient>"


def _read(tmp_path, text, encoding="utf-8"):
    path = tmp_path / "preset.xml"
    path.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
    return read_pdn_gradient(path)


def _refused(tmp_path, text, words, encoding="utf-8"):
    with pytest.raises(PdnGradientError) as caught:
        _read(tmp_path, text, encoding)
    assert words in str(caught.value)


def _plugin_end(stops):
    """The plugin's colour half a step below its gradient's top end, which
    is what an imported preset's last stop holds."""
    return plugin_get_color([(p, (*c, 255)) for p, c in stops], 254.5 / 255)[:3]


def _near(ours, theirs):
    return max(abs(a - b) for a, b in zip(ours, theirs)) <= 1


def test_the_readme_example_reads_every_value(tmp_path):
    values = _read(tmp_path, README_EXAMPLE)
    end = values["gradient"][-1]
    assert end[0] == 255
    assert _near(end[1], _plugin_end([(0, (0, 0, 0)), (0.75, (255, 0, 0)), (1, (255,) * 3)]))
    assert values == {
        "source": "stops",
        "gradient": ((0.5, (0, 0, 0)), (191.75, (255, 0, 0)), end),
        "reverse": False,
        "interpolation": INTERP_LINEAR,
        "smooth": False,
        "channel": "luma",
        "offset": 0,
        "wrap": True,
        "alpha": "gradient",
    }


def test_an_old_file_with_positions_is_a_partial_preset(tmp_path):
    values = _read(
        tmp_path,
        _xml([(0, 0, 0), (255, 255, 255)], [0, 0.5], header=OLD_HEADER),
    )
    assert set(values) == {"source", "gradient", "reverse", "interpolation", "smooth"}
    assert values["gradient"] == ((0.5, (0, 0, 0)), (128, (255, 255, 255)))


def test_an_old_file_without_positions_spaces_its_colours_evenly(tmp_path):
    values = _read(tmp_path, _xml([(0, 0, 0), (9, 9, 9), (255, 255, 255)], header=OLD_HEADER))
    assert set(values) == {"source", "gradient", "reverse", "interpolation", "smooth"}
    assert [p for p, _c in values["gradient"]] == [0.5, 128, 255]


def test_a_pure_blue_stop_reads_as_blue(tmp_path):
    """The element is BGRA, so reading attributes by position would make it red."""
    values = _read(tmp_path, _xml([(0, 0, 255), (0, 0, 255)], [0, 1]))
    assert values["gradient"][0][1] == (0, 0, 255)


def test_alpha_stops_keep_their_alpha(tmp_path):
    values = _read(tmp_path, _xml([(255, 0, 0, 0), (0, 255, 0, 128)], [0, 0.5]))
    assert values["gradient"] == ((0.5, (255, 0, 0, 0)), (128, (0, 255, 0, 128)))


def test_colours_pair_with_positions_then_sort_stably(tmp_path):
    values = _read(
        tmp_path, _xml([(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4)], [1, 0.5, 0, 0.5])
    )
    assert [c for _p, c in values["gradient"]][:3] == [(3, 3, 3), (2, 2, 2), (4, 4, 4)]


def test_one_colour_is_a_flat_ramp(tmp_path):
    values = _read(tmp_path, _xml([(10, 20, 30)], [0.4]))
    assert values["gradient"] == ((0, (10, 20, 30)), (255, (10, 20, 30)))


def test_the_half_step_shift_moves_the_ends(tmp_path):
    values = _read(tmp_path, _xml([(0, 0, 0), (255, 255, 255)], [0, 1]))
    assert [p for p, _c in values["gradient"]] == [0.5, 255]


STEEP = [(0, 0, 0), (40, 0, 120), (255, 0, 0), (255, 220, 0), (255, 255, 255)]
STEEP_AT = [0, 0.3, 0.55, 0.9, 1]


def test_the_imported_ramp_is_the_plugins_sampled_half_a_step_lower(tmp_path):
    """Within 1 per channel of the plugin's gradient at `(i - 0.5) / 255`,
    the end colours included. Reddens by several levels if the shift is
    dropped, or if a stop pushed past 255 keeps its own colour there."""
    values = _read(tmp_path, _xml(STEEP, STEEP_AT))
    ours = build_ramp_rgba(values["gradient"], interpolation=INTERP_LINEAR).astype(int)
    stops = [(p, (*c, 255)) for p, c in zip(STEEP_AT, STEEP)]
    theirs = np.array([plugin_get_color(stops, (i - 0.5) / 255) for i in range(256)])
    worst = int(np.abs(ours - theirs).max())
    assert worst <= 1, (worst, int(np.abs(ours - theirs).max(axis=1).argmax()))


def test_a_hard_edge_at_the_end_keeps_the_colour_before_it(tmp_path):
    """Both stops land past 255, so the blue after the edge never shows."""
    stops = [(0, (0, 0, 0)), (1, (200, 0, 0)), (1, (0, 0, 255))]
    values = _read(tmp_path, _xml([c for _p, c in stops], [p for p, _c in stops]))
    assert len(values["gradient"]) == 2
    position, colour = values["gradient"][-1]
    assert position == 255 and _near(colour, _plugin_end(stops)) and colour[2] == 0


def test_offset_wraps_modulo_256_and_holds_without_wrap(tmp_path):
    assert _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes='Offset="300"'))["offset"] == 44
    assert _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes='Offset="-300"'))["offset"] == -44
    huge = "1" * 400
    assert _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes=f'Offset="{huge}"'))["offset"] == (
        int(huge) % 256
    )
    held = _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes='Offset="300" Wrap="0"'))
    assert held["offset"] == 255 and held["wrap"] is False


def test_one_setting_brings_the_other_three_at_the_plugins_defaults(tmp_path):
    values = _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes='LockAlpha="1"'))
    assert (values["channel"], values["offset"], values["wrap"], values["alpha"]) == (
        "luma",
        0,
        True,
        "keep",
    )


def test_booleans_read_in_all_four_forms_and_any_case(tmp_path):
    for text, expected in (("true", True), ("FALSE", False), ("1", True), ("0", False)):
        values = _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes=f'Wrap="{text}"'))
        assert values["wrap"] is expected


def test_every_channel_letter_maps(tmp_path):
    values = _read(tmp_path, _xml([(0, 0, 0)] * 2, attributes='InputChannel="H"'))
    assert values["channel"] == "hue"


@pytest.mark.parametrize(
    "text, words",
    [
        (_xml([(0, 0, 0), (1, 1, 1)], [0]), "2 colours but 1 positions"),
        ('<?xml version="1.0"?><Gradient><Positions/></Gradient>', "no Colors"),
        ("<Gradient><Colors></Colors></Gradient>", "no colours"),
        ('<Gradient><Colors><ColorBgra B="0" G="0" A="255"/></Colors></Gradient>', "no R"),
        ('<Gradient><Colors><ColorBgra B="0" G="x" R="0" A="9"/></Colors></Gradient>', "G"),
        ('<Gradient><Colors><ColorBgra B="0" G="0" R="256" A="9"/></Colors></Gradient>', "R"),
        (_xml([(0, 0, 0)] * 2, ["NaN", 1]), "finite"),
        (_xml([(0, 0, 0)], ["NaN"]), "finite"),
        (_xml([(0, 0, 0)], [0, 1]), "1 colours but 2 positions"),
        (_xml([(0, 0, 0)] * 2, ["half", 1]), "not a number"),
        (_xml([(0, 0, 0)] * 2, attributes='InputChannel="Q"'), "InputChannel"),
        (_xml([(0, 0, 0)] * 2, attributes='Offset="1.5"'), "Offset"),
        (_xml([(0, 0, 0)] * 2, attributes='Wrap="yes"'), "Wrap"),
        ("<Gradient><Colors>", "XML"),
        ("<Palette/>", "root"),
        (
            '<?xml version="1.0"?><!DOCTYPE Gradient><Gradient><Colors/></Gradient>',
            "DTD",
        ),
    ],
)
def test_each_refusal_says_why(tmp_path, text, words):
    _refused(tmp_path, text, words)


def test_a_file_at_the_stop_cap_reads_and_one_more_colour_is_refused(tmp_path):
    """256 colours reads (the half-step shift folds the last colour into one
    stop at 255, so the count stays 256); 257 is refused with the cap named.
    Out of the refusal table above, whose test ids hold the whole file."""
    colours = [(i, 255 - i, i // 2) for i in range(256)]
    gradient = _read(tmp_path, _xml(colours, header=OLD_HEADER))["gradient"]
    assert len(gradient) == 256
    assert validate_stops(gradient) is None
    _refused(tmp_path, _xml([(0, 0, 0)] * 257), "at most 256")


def test_a_utf16_file_with_an_internal_entity_is_refused(tmp_path):
    """Its bytes hold no ASCII `<!DOCTYPE`, so only a parser-level refusal
    stops the entity expanding."""
    text = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<!DOCTYPE Gradient [<!ENTITY lots "255">]>\n'
        '<Gradient><Colors><ColorBgra B="&lots;" G="0" R="0" A="255"/>'
        '<ColorBgra B="0" G="0" R="0" A="255"/></Colors></Gradient>'
    )
    data = text.encode("utf-16")
    assert b"<!DOCTYPE" not in data
    _refused(tmp_path, data, "DTD")


def test_an_oversize_file_is_refused(tmp_path):
    text = _xml([(0, 0, 0)] * 2).replace("<Colors>", " " * MAX_BYTES + "<Colors>")
    _refused(tmp_path, text, "too large")


def test_an_unknown_xml_encoding_is_a_refusal():
    with pytest.raises(PdnGradientError, match="not readable as XML"):
        pdn_gradient.read_pdn_gradient_bytes(
            b'<?xml version="1.0" encoding="no-such-enc"?><Gradient/>'
        )
