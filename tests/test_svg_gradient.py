"""SVG gradient import, on synthetic files only."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtGui import QColor

from daubed.core.gradient_map import build_ramp_rgba
from daubed.io import svg_gradient
from daubed.io.svg_gradient import (
    NAMED_COLOURS,
    SvgGradientError,
    parse_colour,
    read_svg_gradients,
)

XLINK = 'xmlns:xlink="http://www.w3.org/1999/xlink"'


def _svg(body, *, head="", attrs=""):
    return (
        f'<?xml version="1.0"?>{head}<svg xmlns="http://www.w3.org/2000/svg" {XLINK} {attrs}>'
        f"<defs>{body}</defs></svg>"
    )


def _gradient(identifier, *stops, tag="linearGradient", attrs=""):
    return f'<{tag} id="{identifier}" {attrs}>{"".join(stops)}</{tag}>'


def _stop(offset, colour="#000000", extra=""):
    return f'<stop offset="{offset}" stop-color="{colour}" {extra}/>'


TWO = (_stop(0, "#ff0000"), _stop(1, "#0000ff"))


def _read(tmp_path, text, name="ramp.svg", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return read_svg_gradients(path)


def _one(tmp_path, *stops, attrs=""):
    presets, refused = _read(tmp_path, _svg(_gradient("g", *stops, attrs=attrs)))
    assert refused == [] and len(presets) == 1
    return presets[0]


def test_a_linear_gradient_is_one_preset_named_by_the_file(tmp_path):
    name, values = _one(tmp_path, *TWO)
    assert name == "ramp"
    assert values["gradient"] == ((0, (255, 0, 0)), (255, (0, 0, 255)))
    assert values["interpolation"] == "srgb" and values["smooth"] is False


def test_a_radial_gradient_reads_the_same(tmp_path):
    presets, _refused = _read(tmp_path, _svg(_gradient("g", *TWO, tag="radialGradient")))
    assert presets[0][1]["gradient"] == ((0, (255, 0, 0)), (255, (0, 0, 255)))


def test_two_gradients_give_two_presets_named_by_id(tmp_path):
    other = _gradient("b", _stop(0, "#00ff00"), _stop(1, "#000000"))
    presets, _refused = _read(tmp_path, _svg(_gradient("a", *TWO) + other))
    assert [name for name, _values in presets] == ["ramp - a", "ramp - b"]


def test_a_gradient_without_an_id_is_named_by_its_place(tmp_path):
    other = '<linearGradient><stop stop-color="#111"/><stop offset="1"/></linearGradient>'
    presets, _refused = _read(tmp_path, _svg(_gradient("a", *TWO) + other))
    assert [name for name, _values in presets] == ["ramp - a", "ramp - 2"]


def test_a_stop_in_a_prefixed_document_counts(tmp_path):
    text = (
        '<svg:svg xmlns:svg="http://www.w3.org/2000/svg"><svg:linearGradient id="g">'
        '<svg:stop offset="0" stop-color="#fff"/><svg:stop offset="1" stop-color="#000"/>'
        "</svg:linearGradient></svg:svg>"
    )
    assert _read(tmp_path, text)[0][0][1]["gradient"][0] == (0, (255, 255, 255))


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        ("#abc", (170.0, 187.0, 204.0, 1.0)),
        ("#A0b1C2", (160.0, 177.0, 194.0, 1.0)),
        ("rgb(1, 2, 3)", (1.0, 2.0, 3.0, 1.0)),
        ("rgb(1 2 3)", (1.0, 2.0, 3.0, 1.0)),
        ("RGB(100%, 0%, 50%)", (255.0, 0.0, 127.5, 1.0)),
        ("rgba(1, 2, 3, 0.5)", (1.0, 2.0, 3.0, 0.5)),
        ("rgba(1, 2, 3, 50%)", (1.0, 2.0, 3.0, 0.5)),
        ("rgb(1 2 3 / 25%)", (1.0, 2.0, 3.0, 0.25)),
        ("rgb(300, -5, 3)", (255.0, 0.0, 3.0, 1.0)),
        ("  Tomato ", (255.0, 99.0, 71.0, 1.0)),
        ("transparent", (0.0, 0.0, 0.0, 0.0)),
    ),
)
def test_each_colour_form_reads(text, expected):
    assert parse_colour(text) == expected


@pytest.mark.parametrize("text", ("#ab", "#abcd", "notacolour", "rgb(1,2)", "rgb(a,b,c)", ""))
def test_a_colour_this_cannot_read_is_refused(text):
    with pytest.raises(SvgGradientError):
        parse_colour(text)


def test_the_named_table_agrees_with_qt_on_every_name_qt_has():
    names = {name for name in QColor.colorNames() if name != "transparent"}
    assert names <= set(NAMED_COLOURS)
    for name in sorted(names):
        red, green, blue = QColor(name).getRgb()[:3]
        assert NAMED_COLOURS[name] == (red << 16) | (green << 8) | blue, name


def test_a_style_colour_beats_the_presentation_attribute(tmp_path):
    stop = '<stop offset="0" stop-color="#ff0000" style="stop-color:#00ff00;stop-opacity:0.5"/>'
    _name, values = _one(tmp_path, stop, _stop(1, "#00ff00", 'stop-opacity="0.5"'))
    assert values["gradient"] == ((0, (0, 255, 0, 128)), (255, (0, 255, 0, 128)))


def test_a_stop_with_no_colour_is_opaque_black(tmp_path):
    _name, values = _one(tmp_path, '<stop offset="0"/>', _stop(1, "#ffffff"))
    assert values["gradient"][0] == (0, (0, 0, 0))


def test_stop_opacity_and_a_colours_own_alpha_multiply(tmp_path):
    _name, values = _one(
        tmp_path,
        _stop(0, "rgba(255,0,0,0.5)", 'stop-opacity="50%"'),
        _stop(1, "rgba(255,0,0,0.5)", 'stop-opacity="50%"'),
    )
    assert values["gradient"][0] == (0, (255, 0, 0, 64))


def test_offsets_read_as_numbers_or_percentages_and_clamp(tmp_path):
    _name, values = _one(
        tmp_path, _stop("-1", "#111"), _stop("20%", "#222"), _stop("1.5", "#333")
    )
    assert [stop[0] for stop in values["gradient"]] == [0, 51, 255]


def test_offsets_are_held_monotonic(tmp_path):
    _name, values = _one(tmp_path, _stop(0.5, "#111"), _stop(0.25, "#eee"), _stop(1, "#333"))
    assert [stop[0] for stop in values["gradient"]] == [127.5, 127.5, 255]


def test_two_stops_at_one_offset_are_a_hard_step(tmp_path):
    _name, values = _one(
        tmp_path, _stop(0, "#000"), _stop(0.5, "#fff"), _stop(0.5, "#f00"), _stop(1, "#00f")
    )
    ramp = build_ramp_rgba(values["gradient"])
    assert ramp[127, 1] >= 250 and tuple(ramp[128, :3])[1] == 0


def test_every_stop_at_one_offset_keeps_the_outer_two(tmp_path):
    _name, values = _one(tmp_path, _stop(0.5, "#111"), _stop(0.5, "#222"), _stop(0.5, "#333"))
    assert values["gradient"] == ((127.5, (17, 17, 17)), (127.5, (51, 51, 51)))


def test_a_hard_step_at_either_end_keeps_the_colour_beyond_it(tmp_path):
    _name, values = _one(
        tmp_path, _stop(0.25, "#111"), _stop(0.25, "#222"), _stop(1, "#333"), _stop(1, "#444")
    )
    assert [stop[1][0] for stop in values["gradient"]] == [0x11, 0x22, 0x33, 0x44]
    ramp = build_ramp_rgba(values["gradient"])
    assert ramp[0, 0] == 0x11 and ramp[255, 0] == 0x44


def test_a_single_stop_is_a_flat_ramp(tmp_path):
    assert _one(tmp_path, _stop(0.5, "#123456"))[1]["gradient"] == (
        (0, (18, 52, 86)),
        (255, (18, 52, 86)),
    )


def test_blending_two_alphas_keeps_colour_and_opacity_separate(tmp_path):
    _name, values = _one(tmp_path, _stop(0, "#ff0000"), _stop(1, "#0000ff", 'stop-opacity="0"'))
    ramp = build_ramp_rgba(values["gradient"]).astype(int)
    assert np.abs(ramp[127, :3] - (128, 0, 127)).max() <= 1


def test_linear_rgb_imports_as_linear_light(tmp_path):
    _name, values = _one(tmp_path, *TWO, attrs='color-interpolation="linearRGB"')
    assert values["interpolation"] == "linear"
    _name, values = _one(tmp_path, *TWO, attrs='style="color-interpolation:linearRGB"')
    assert values["interpolation"] == "linear"


def test_an_xlink_href_chain_takes_the_stops_it_reaches(tmp_path):
    body = (
        '<linearGradient id="top" xlink:href="#mid"/>'
        '<linearGradient id="mid" href="#base"/>' + _gradient("base", *TWO)
    )
    presets, refused = _read(tmp_path, _svg(body))
    assert refused == [] and len(presets) == 1 and presets[0][0] == "ramp"


def test_a_gradient_with_its_own_stops_does_not_follow_its_href(tmp_path):
    own = _gradient("a", _stop(0, "#010101"), _stop(1, "#020202"), attrs='href="#missing"')
    presets, refused = _read(tmp_path, _svg(own))
    assert refused == [] and presets[0][1]["gradient"][0][1] == (1, 1, 1)


def test_a_cycle_is_refused(tmp_path):
    body = '<linearGradient id="a" href="#b"/><linearGradient id="b" href="#a"/>'
    with pytest.raises(SvgGradientError) as caught:
        _read(tmp_path, _svg(body))
    assert "back to itself" in str(caught.value)


def test_a_chain_past_the_limit_is_refused(tmp_path):
    limit = svg_gradient.MAX_REFERENCES
    chain = "".join(
        f'<linearGradient id="g{k}" href="#g{k + 1}"/>' for k in range(limit + 1)
    ) + _gradient(f"g{limit + 1}", *TWO)
    presets, refused = _read(tmp_path, _svg(chain))
    assert [name for name, _reason in refused] == ["ramp - g0"]
    assert len(presets) == 1


def test_a_refused_gradient_leaves_the_rest_of_the_file(tmp_path):
    body = (
        _gradient("good", *TWO)
        + _gradient("current", _stop(0, "currentColor"), _stop(1, "#fff"))
        + _gradient("inherited", _stop(0, "inherit"), _stop(1, "#fff"))
        + '<linearGradient id="dangling" href="#gone"/>'
        + '<linearGradient id="elsewhere" href="other.svg#g"/>'
    )
    presets, refused = _read(tmp_path, _svg(body))
    assert [name for name, _values in presets] == ["ramp"]
    assert [name for name, _reason in refused] == [
        "ramp - current",
        "ramp - inherited",
        "ramp - dangling",
        "ramp - elsewhere",
    ]


def test_a_bad_offset_refuses_that_gradient(tmp_path):
    with pytest.raises(SvgGradientError) as caught:
        _read(tmp_path, _svg(_gradient("g", _stop("nan"), _stop(1))))
    assert "offset" in str(caught.value)


@pytest.mark.parametrize(
    ("head", "words"),
    (
        ('<!DOCTYPE svg [<!ENTITY a "b">]>', "DTD"),
        ("<!DOCTYPE svg [<!ELEMENT svg ANY>]>", "DTD"),
    ),
)
def test_an_internal_subset_is_refused(tmp_path, head, words):
    with pytest.raises(SvgGradientError) as caught:
        _read(tmp_path, _svg(_gradient("g", *TWO), head=head))
    assert words in str(caught.value)


def test_a_utf16_internal_entity_is_refused(tmp_path):
    text = _svg(_gradient("g", *TWO), head='<!DOCTYPE svg [<!ENTITY a "b">]>').replace(
        '<?xml version="1.0"?>', '<?xml version="1.0" encoding="UTF-16"?>'
    )
    with pytest.raises(SvgGradientError) as caught:
        _read(tmp_path, text, encoding="utf-16")
    assert "DTD" in str(caught.value)


def test_a_doctype_naming_only_an_external_dtd_reads(tmp_path):
    head = (
        '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" '
        '"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">'
    )
    assert len(_read(tmp_path, _svg(_gradient("g", *TWO), head=head))[0]) == 1


@pytest.mark.parametrize(
    ("text", "words"),
    (
        ("<svg", "XML"),
        ("<html/>", "root element"),
        (_svg(""), "no gradients"),
        (_svg('<linearGradient id="empty"/>'), "no gradients"),
    ),
)
def test_a_file_with_no_usable_gradient_is_refused(tmp_path, text, words):
    with pytest.raises(SvgGradientError) as caught:
        _read(tmp_path, text)
    assert words in str(caught.value)


def test_more_stops_than_a_gradient_holds_refuses_that_gradient(tmp_path):
    stops = [_stop(k / 299, f"#{k % 2 * 255:02x}0000") for k in range(300)]
    with pytest.raises(SvgGradientError) as caught:
        _read(tmp_path, _svg(_gradient("g", *stops)))
    assert "at most 256" in str(caught.value)


def test_the_read_is_bounded(tmp_path):
    path = tmp_path / "huge.svg"
    path.write_bytes(b"<svg>" + b" " * svg_gradient.MAX_BYTES)
    with pytest.raises(SvgGradientError) as caught:
        read_svg_gradients(path)
    assert "too large" in str(caught.value)


@pytest.mark.parametrize("encoding", ["no-such-enc", "rot13", "cp932"])
def test_an_encoding_python_cannot_use_is_a_refusal(tmp_path, encoding):
    text = f'<?xml version="1.0" encoding="{encoding}"?><svg/>'
    with pytest.raises(SvgGradientError, match="not readable as XML"):
        _read(tmp_path, text)


def test_a_file_of_many_gradients_reads_the_cap_and_says_so():
    stops = '<stop offset="0" stop-color="#{0:06x}"/><stop offset="1"/>'
    body = "".join(
        f'<linearGradient id="g{n}">{stops.format(n)}</linearGradient>'
        for n in range(svg_gradient.MAX_GRADIENTS + 5)
    )
    text = f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>'
    presets, refused = svg_gradient.read_svg_gradients_bytes(text.encode(), "many")
    assert len(presets) == svg_gradient.MAX_GRADIENTS
    assert [name for name, _why in refused] == ["many"]
    assert str(svg_gradient.MAX_GRADIENTS + 5) in refused[0][1]
