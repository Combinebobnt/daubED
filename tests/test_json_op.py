"""Parsing a `.json` addon unit into an `Operation`: the LUT/curve shape,
the expression shape, and two positive controls: an unsafe expression is
refused through the JSON path, and the LUT path matches Invert byte for byte.

Never drives `daubed.addons.load_addons` here: that seam (discovery, no
consent, rollback, Diagnostics) is `test_addons.py`'s job. This file is only
about whether a JSON document turns into a correct `Operation`, the same
split `test_ops.py` keeps between the registry and the two builtins.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.selection import Selection
from daubed.ops import json_op
from daubed.ops.base import MENU_ADJUSTMENTS, MENU_EFFECTS
from daubed.ops.invert import InvertOperation
from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc

# ----------------------------------------------------------------------
# LUT building
# ----------------------------------------------------------------------


def test_build_lut_linear_interpolates_between_two_points():
    lut = json_op._build_lut([[0, 0], [255, 255]])
    assert lut[0] == 0
    assert lut[255] == 255
    assert lut[128] == 128  # exact on this particular curve


def test_build_lut_matches_invert_exactly():
    """The curve the byte-identical control below relies on: `y = 255 - x`
    is exactly linear, so every one of the 256 entries must match, not just
    the endpoints."""
    lut = json_op._build_lut([[0, 255], [255, 0]])
    expected = (255 - np.arange(256)).astype(np.uint8)
    np.testing.assert_array_equal(lut, expected)


def test_build_lut_rounds_a_genuinely_fractional_interpolated_value():
    """Every other curve in this file (the identity ramp, the Invert
    negation) is exactly linear with an integer slope, so an interpolated
    value is always already a whole number and a rounding bug (truncating
    instead of rounding, or half-to-even instead of half-up) would pass
    unnoticed. `[[0, 0], [3, 10]]` is not: `x=1` interpolates to `10/3 =
    3.333...` and `x=2` to `20/3 = 6.667...`, so this is the case that
    actually exercises `np.round` rather than merely calling it."""
    lut = json_op._build_lut([[0, 0], [3, 10]])
    assert lut[1] == 3
    assert lut[2] == 7


def test_build_lut_holds_flat_beyond_the_last_point():
    lut = json_op._build_lut([[50, 10], [200, 200]])
    assert lut[0] == 10
    assert lut[255] == 200


def test_build_lut_rejects_an_empty_list():
    with pytest.raises(json_op.JsonOperationError):
        json_op._build_lut([])


def test_build_lut_rejects_unsorted_points():
    with pytest.raises(json_op.JsonOperationError, match="sorted"):
        json_op._build_lut([[200, 0], [0, 255]])


def test_build_lut_rejects_duplicate_x():
    with pytest.raises(json_op.JsonOperationError, match="sorted"):
        json_op._build_lut([[10, 0], [10, 255]])


@pytest.mark.parametrize("point", [[-1, 0], [0, 256], [1.5, 0], [True, 0]])
def test_build_lut_rejects_out_of_range_or_non_integer_points(point):
    with pytest.raises(json_op.JsonOperationError):
        json_op._build_lut([point, [255, 255]])


def test_lut_channels_uses_points_shorthand_for_all_three():
    channels = json_op._lut_channels({"points": [[0, 255], [255, 0]]})
    assert set(channels) == {"r", "g", "b"}
    np.testing.assert_array_equal(channels["r"], channels["g"])
    np.testing.assert_array_equal(channels["r"], channels["b"])


def test_lut_channels_requires_all_three_when_channels_given():
    with pytest.raises(json_op.JsonOperationError, match="'b'"):
        json_op._lut_channels(
            {"channels": {"r": [[0, 0], [255, 255]], "g": [[0, 0], [255, 255]]}}
        )


def test_lut_channels_requires_channels_or_points():
    with pytest.raises(json_op.JsonOperationError):
        json_op._lut_channels({})


# ----------------------------------------------------------------------
# Building the class: shared metadata
# ----------------------------------------------------------------------


def _lut_data(**overrides):
    data = {
        "name": "stub_lut",
        "title": "Stub LUT",
        "status_tip": "A stub LUT operation.",
        "kind": "lut",
        "points": [[0, 255], [255, 0]],
    }
    data.update(overrides)
    return data


def test_a_lut_operation_carries_the_declared_metadata():
    cls = json_op._build_class(_lut_data())
    assert cls.name == "stub_lut"
    assert cls.title == "Stub LUT"
    assert cls.status_tip == "A stub LUT operation."
    assert cls.menu == MENU_ADJUSTMENTS


def test_a_json_operation_edits_only_the_palette_of_a_locked_indexed_layer():
    """Every JSON operation goes through the RGB palette-space seam, so on an
    indexed image it is a palette edit a lock does not stop."""
    cls = json_op._build_class(_lut_data())
    indexed = indexed_doc()
    indexed.active_layer.locked = True
    assert cls().can_run(indexed).enabled
    truecolour = rgba_doc()
    truecolour.active_layer.locked = True
    assert cls().can_run(truecolour).reason == "L0 is locked."


def test_menu_defaults_to_adjustments_when_omitted():
    cls = json_op._build_class(_lut_data())
    assert cls.menu == MENU_ADJUSTMENTS


def test_menu_may_be_declared_as_effects():
    cls = json_op._build_class(_lut_data(menu=MENU_EFFECTS))
    assert cls.menu == MENU_EFFECTS


def test_an_unrecognised_menu_is_refused():
    with pytest.raises(json_op.JsonOperationError, match="menu"):
        json_op._build_class(_lut_data(menu="adjustment"))


def test_a_declared_category_is_carried_onto_the_class():
    cls = json_op._build_class(_lut_data(category="Edges"))
    assert cls.category == "Edges"


def test_category_defaults_to_top_level_when_omitted():
    assert "category" not in _lut_data()
    cls = json_op._build_class(_lut_data())
    assert cls.category == ""


def test_category_is_stripped_of_surrounding_whitespace():
    cls = json_op._build_class(_lut_data(category="  My Filters \t"))
    assert cls.category == "My Filters"


@pytest.mark.parametrize("category", [5, None, ["Edges"], {"label": "Edges"}, True])
def test_a_non_string_category_is_refused(category):
    with pytest.raises(json_op.JsonOperationError, match="'category' must be a string"):
        json_op._build_class(_lut_data(category=category))


def test_an_unknown_category_label_is_accepted_rather_than_refused():
    """Open labels: a label no builtin uses opens a submenu of its own, so a
    misspelling is a visible extra submenu, never a load-time refusal."""
    cls = json_op._build_class(_lut_data(category="Edgse"))
    assert cls.category == "Edgse"


# ----------------------------------------------------------------------
# The "icon" key
# ----------------------------------------------------------------------


def test_icon_defaults_to_no_icon_when_omitted():
    assert "icon" not in _lut_data()
    assert json_op._build_class(_lut_data()).icon == ""


@pytest.mark.parametrize("icon", ["file-open", "no-such-icon", ""])
def test_an_icon_name_is_passed_through_unchecked(icon):
    """Refusing an unknown name is the registry's job, for both addon shapes,
    so this layer does not second-guess it."""
    assert json_op._build_class(_lut_data(icon=icon)).icon == icon


def test_an_icon_name_is_stripped_like_the_category():
    assert json_op._build_class(_lut_data(icon=" file-open\t")).icon == "file-open"


@pytest.mark.parametrize("icon", [5, None, ["file-open"], {"name": "file-open"}, True])
def test_a_non_string_icon_is_refused(icon):
    with pytest.raises(json_op.JsonOperationError, match="'icon' must be a string"):
        json_op._build_class(_lut_data(icon=icon))


def test_a_relative_png_resolves_to_an_addon_path(write_png_icon, tmp_path):
    (tmp_path / "icons").mkdir()
    path = write_png_icon("icons/mine.png")
    cls = json_op._build_class(_lut_data(icon="icons/mine.png"), tmp_path)
    assert cls.icon == f"addon:{path.resolve()}"


def test_a_bare_png_filename_is_a_path_too(write_png_icon, tmp_path):
    path = write_png_icon("mine.png")
    cls = json_op._build_class(_lut_data(icon="mine.png"), tmp_path)
    assert cls.icon == f"addon:{path.resolve()}"


def test_load_operation_reads_a_png_icon_beside_the_json_file(write_png_icon, tmp_path):
    """The folder a relative icon is read from is the `.json` file's own,
    which only `load_operation` knows."""
    path = write_png_icon("mine.png")
    unit = tmp_path / "stub.json"
    unit.write_text(json.dumps(_lut_data(icon="mine.png")))
    assert json_op.load_operation(unit).icon == f"addon:{path.resolve()}"


def test_a_png_icon_with_no_folder_to_read_it_from_is_refused(write_png_icon):
    write_png_icon("mine.png")
    with pytest.raises(json_op.JsonOperationError, match="no folder"):
        json_op._build_class(_lut_data(icon="mine.png"))


def test_an_absolute_png_path_is_refused_even_inside_the_folder(write_png_icon, tmp_path):
    path = write_png_icon("mine.png")
    with pytest.raises(json_op.JsonOperationError, match="relative to the .json file"):
        json_op._build_class(_lut_data(icon=str(path)), tmp_path)


def test_a_png_path_leading_out_of_the_folder_is_refused(write_png_icon, tmp_path):
    """The PNG exists and is valid, so only the containment check refuses it."""
    write_png_icon("outside.png")
    folder = tmp_path / "addon"
    folder.mkdir()
    with pytest.raises(json_op.JsonOperationError, match="outside the folder"):
        json_op._build_class(_lut_data(icon="../outside.png"), folder)


def test_a_symlink_inside_the_folder_pointing_out_of_it_is_refused(write_png_icon, tmp_path):
    target = write_png_icon("outside.png")
    folder = tmp_path / "addon"
    folder.mkdir()
    (folder / "link.png").symlink_to(target)
    with pytest.raises(json_op.JsonOperationError, match="outside the folder"):
        json_op._build_class(_lut_data(icon="link.png"), folder)


def test_a_dot_dot_that_stays_inside_the_folder_is_accepted(write_png_icon, tmp_path):
    (tmp_path / "icons").mkdir()
    path = write_png_icon("mine.png")
    cls = json_op._build_class(_lut_data(icon="icons/../mine.png"), tmp_path)
    assert cls.icon == f"addon:{path.resolve()}"


def test_a_missing_png_is_refused_naming_the_key(tmp_path):
    """Refused here with the JSON key in the message, not left to the
    registry's own check of the same file, whose message has no key in it."""
    with pytest.raises(json_op.JsonOperationError, match="'icon'.*does not exist"):
        json_op._build_class(_lut_data(icon="absent.png"), tmp_path)


def test_a_file_that_is_not_really_a_png_is_refused(tmp_path):
    (tmp_path / "fake.png").write_bytes(b"GIF89a" + b"\x00" * 40)
    with pytest.raises(json_op.JsonOperationError, match="'icon'.*not a PNG"):
        json_op._build_class(_lut_data(icon="fake.png"), tmp_path)


def test_an_oversize_declared_png_is_refused(write_png_icon, tmp_path):
    write_png_icon("huge.png", width=100000, height=100000, header_only=True)
    with pytest.raises(json_op.JsonOperationError, match="100000x100000"):
        json_op._build_class(_lut_data(icon="huge.png"), tmp_path)


@pytest.mark.parametrize("icon", ["icons/mine.gif", "icons/mine", "sub\\mine.bmp"])
def test_a_file_icon_that_is_not_a_png_by_name_is_refused(icon, tmp_path):
    with pytest.raises(json_op.JsonOperationError, match="must be a .png"):
        json_op._build_class(_lut_data(icon=icon), tmp_path)


@pytest.mark.parametrize("icon", ["addon:/tmp/mine.png", "addon:mine"])
def test_the_addon_prefix_is_refused_in_json(icon, tmp_path):
    """A `.json` file names its PNG relative to itself; the prefix would let it
    name an absolute path the containment check never sees."""
    with pytest.raises(json_op.JsonOperationError, match=r"may not use the 'addon:' prefix"):
        json_op._build_class(_lut_data(icon=icon), tmp_path)


@pytest.mark.parametrize("key", ["name", "title", "status_tip"])
def test_a_missing_required_string_is_refused(key):
    data = _lut_data()
    del data[key]
    with pytest.raises(json_op.JsonOperationError, match=key):
        json_op._build_class(data)


@pytest.mark.parametrize("key", ["name", "title", "status_tip"])
def test_a_blank_required_string_is_refused(key):
    with pytest.raises(json_op.JsonOperationError, match=key):
        json_op._build_class(_lut_data(**{key: "   "}))


def test_an_unknown_kind_is_refused():
    with pytest.raises(json_op.JsonOperationError, match="kind"):
        json_op._build_class(_lut_data(kind="not-a-kind"))


def test_a_non_object_top_level_is_refused():
    with pytest.raises(json_op.JsonOperationError):
        json_op._build_class(["not", "an", "object"])


# ----------------------------------------------------------------------
# LUT apply()
# ----------------------------------------------------------------------


def test_a_lut_operation_applies_via_apply_rgb_transform():
    cls = json_op._build_class(_lut_data())
    doc = indexed_doc()
    before = doc.palette
    changed = cls().apply(doc, {})
    assert changed is True
    after = doc.palette
    assert len(after) == len(before)
    assert after.trns_length == before.trns_length
    np.testing.assert_array_equal(after.entries[:, 3], before.entries[:, 3])


def test_a_lut_operation_has_no_options():
    cls = json_op._build_class(_lut_data())
    assert cls().options_schema() == ()


def test_a_lut_operation_refuses_a_selection_on_an_indexed_document():
    cls = json_op._build_class(_lut_data())
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = cls().availability(doc)
    assert availability.enabled is False
    assert availability.reason


def test_a_lut_operation_is_available_on_a_truecolour_selection():
    cls = json_op._build_class(_lut_data())
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert cls().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Positive control 2: the LUT half matches Invert's own fixture, byte for byte
# ----------------------------------------------------------------------


def test_a_lut_operation_matches_invert_byte_for_byte():
    """Invert's JSON equivalent (`y = 255 - x` on all three channels),
    pointed at the identical adversarial fixture `InvertOperation`'s own
    tests use, must produce the identical palette: same length, same
    `trns_length`, same alpha column, same negated RGB. This is what proves
    the data path and the code path agree rather than merely both running.
    """
    palette = adversarial_palette()
    json_doc = indexed_doc(palette=palette)
    code_doc = indexed_doc(palette=adversarial_palette())

    json_cls = json_op._build_class(
        {
            "name": "json_invert",
            "title": "JSON Invert",
            "status_tip": "Invert, expressed as a LUT.",
            "kind": "lut",
            "points": [[0, 255], [255, 0]],
        }
    )
    json_cls().apply(json_doc, {})
    InvertOperation().apply(code_doc, {})

    np.testing.assert_array_equal(json_doc.palette.entries, code_doc.palette.entries)
    assert json_doc.palette.trns_length == code_doc.palette.trns_length
    assert len(json_doc.palette) == len(code_doc.palette)


def test_a_lut_operation_applies_distinct_curves_per_channel():
    """The byte-identical-to-Invert control above cannot catch a channel
    transposed with another: Invert's curve is `255 - x` on all three, so
    swapping which LUT feeds which channel is invisible to it. This uses
    three different curves (identity, negation, a flat clamp) precisely so a
    transposition changes the answer. Verified by reverting
    `_lut_transform` to feed `lut_b`/`lut_r` into the swapped channels: this
    test alone went red, `test_a_lut_operation_matches_invert_byte_for_byte`
    stayed green.
    """
    cls = json_op._build_class(
        {
            "name": "distinct_curves",
            "title": "Distinct Curves",
            "status_tip": "One curve per channel.",
            "kind": "lut",
            "channels": {
                "r": [[0, 0], [255, 255]],  # identity
                "g": [[0, 255], [255, 0]],  # negation
                "b": [[0, 128], [255, 128]],  # flat
            },
        }
    )
    doc = indexed_doc()
    before = doc.palette.entries.copy()
    cls().apply(doc, {})
    after = doc.palette.entries

    np.testing.assert_array_equal(after[:, 0], before[:, 0])
    np.testing.assert_array_equal(after[:, 1], 255 - before[:, 1].astype(np.int16))
    np.testing.assert_array_equal(after[:, 2], np.full_like(before[:, 2], 128))


# ----------------------------------------------------------------------
# Expression shape: parameters
# ----------------------------------------------------------------------


def _expr_data(**overrides):
    data = {
        "name": "stub_expr",
        "title": "Stub Expression",
        "status_tip": "A stub expression operation.",
        "kind": "expression",
        "parameters": [
            {
                "type": "int",
                "name": "amount",
                "label": "Amount",
                "minimum": -50,
                "maximum": 50,
                "default": 0,
            }
        ],
        "expressions": {"r": "r + amount", "g": "g + amount", "b": "b + amount"},
    }
    data.update(overrides)
    return data


def test_an_expression_operation_declares_its_int_parameter():
    cls = json_op._build_class(_expr_data())
    schema = cls().options_schema()
    assert len(schema) == 1
    option = schema[0]
    assert isinstance(option, IntOption)
    assert option.name == "amount"
    assert (option.minimum, option.maximum, option.default) == (-50, 50, 0)


def _addon_int(minimum, maximum, **extra):
    data = _expr_data(
        parameters=[
            {
                "type": "int",
                "name": "amount",
                "label": "Amount",
                "minimum": minimum,
                "maximum": maximum,
                "default": 0,
                **extra,
            }
        ]
    )
    return json_op._build_class(data)().options_schema()[0]


def test_a_json_addon_cannot_request_a_slider():
    """The parser exposes only keys reviewed for what an untrusted `.json`
    file can drive: a `"slider"` or `"gradient"` key is ignored either way,
    and the slider comes from the slider rule over the validated bounds."""
    wide = _addon_int(0, 5000, slider=True, gradient="hue-delta")
    assert wide.slider is False
    assert wide.gradient == ""
    narrow = _addon_int(-50, 50, slider=False, gradient="hue-delta")
    assert narrow.slider is True
    assert narrow.gradient == ""


@pytest.mark.parametrize(("maximum", "slider"), [(100, True), (5000, False)])
def test_a_json_addon_parameter_renders_a_slider_by_the_rule(qapp, maximum, slider):
    from daubed.ui.operation_dialog import OperationDialog
    from daubed.ui.option_fields import OptionSliderField

    data = _expr_data(parameters=[
        {"type": "int", "name": "amount", "label": "Amount",
         "minimum": 0, "maximum": maximum, "default": 0}
    ])
    dialog = OperationDialog(json_op._build_class(data)())
    try:
        assert isinstance(dialog._resettable["amount"][1], OptionSliderField) is slider
    finally:
        dialog.deleteLater()


def test_an_expression_operation_declares_a_choice_parameter():
    data = _expr_data(
        parameters=[
            {
                "type": "choice",
                "name": "mode",
                "label": "Mode",
                "choices": [["a", "A"], ["b", "B"]],
                "default": "a",
            }
        ],
        expressions={"r": "r", "g": "g", "b": "b"},
    )
    cls = json_op._build_class(data)
    schema = cls().options_schema()
    assert len(schema) == 1
    assert isinstance(schema[0], ChoiceOption)
    assert schema[0].choices == (("a", "A"), ("b", "B"))


def test_channels_omitted_from_expressions_default_to_identity():
    """Only `r`'s expression is declared; `g` and `b` must come back
    untouched rather than picking up `r`'s expression or raising."""
    data = _expr_data(expressions={"r": "r + amount"})
    cls = json_op._build_class(data)
    doc = rgba_doc()
    before = doc.layers[0].pixels.copy()
    changed = cls().apply(doc, {"amount": 10})
    assert changed is True
    after = doc.layers[0].pixels
    expected_r = np.clip(before[:, :, 0].astype(np.int16) + 10, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(after[:, :, 0], expected_r)
    np.testing.assert_array_equal(after[:, :, 1], before[:, :, 1])
    np.testing.assert_array_equal(after[:, :, 2], before[:, :, 2])


_MINIMAL_INT_PARAM = {"type": "int", "minimum": 0, "maximum": 1, "default": 0}


def test_duplicate_parameter_names_are_refused():
    data = _expr_data(
        parameters=[
            {**_MINIMAL_INT_PARAM, "name": "amount", "label": "A"},
            {**_MINIMAL_INT_PARAM, "name": "amount", "label": "B"},
        ]
    )
    with pytest.raises(json_op.JsonOperationError, match="unique"):
        json_op._build_class(data)


def test_a_parameter_named_after_a_channel_is_refused():
    data = _expr_data(parameters=[{**_MINIMAL_INT_PARAM, "name": "r", "label": "R"}])
    with pytest.raises(json_op.JsonOperationError, match="collides"):
        json_op._build_class(data)


@pytest.mark.parametrize("kind", ["index", "colour", "bool"])
def test_an_index_colour_or_bool_typed_parameter_is_refused(kind):
    """The JSON addon tier can only ever build `IntOption` and `ChoiceOption`
    from untrusted input: an unrecognised 'type' name is a load-time refusal,
    not a silently accepted new parameter kind."""
    data = _expr_data(
        parameters=[{"type": kind, "name": "amount", "label": "Amount", "default": 0}]
    )
    with pytest.raises(json_op.JsonOperationError, match="unknown 'type'"):
        json_op._build_class(data)


def test_an_expression_operation_applies_with_resolved_and_clamped_values():
    cls = json_op._build_class(_expr_data())
    doc = rgba_doc()
    before = doc.layers[0].pixels.copy()
    changed = cls().apply(doc, {"amount": 999})  # clamped to 50 by IntOption
    assert changed is True
    expected = np.clip(before[:, :, :3].astype(np.int16) + 50, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, :3], expected)


def test_a_missing_value_falls_back_to_the_parameter_default():
    cls = json_op._build_class(_expr_data())
    doc = rgba_doc()
    before = doc.layers[0].pixels.copy()
    changed = cls().apply(doc, {})
    assert changed is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Whitelist violations surface through the JSON path too
# ----------------------------------------------------------------------


def test_an_unsafe_expression_is_refused_at_build_time():
    """`compile_expression` raises its own `ExpressionError`, a sibling of
    `JsonOperationError` rather than a subclass (see `json_op`'s module
    docstring), so this is what a `.json` unit's own whitelist violation
    surfaces as. `daubed.addons._load_data_unit` catches `Exception`, which
    covers both."""
    from daubed.ops.expr_interpreter import ExpressionError

    data = _expr_data(expressions={"r": "r.__class__", "g": "g", "b": "b"})
    with pytest.raises(ExpressionError, match="Attribute"):
        json_op._build_class(data)


def test_a_blank_expression_is_refused():
    data = _expr_data(expressions={"r": "   ", "g": "g", "b": "b"})
    with pytest.raises(json_op.JsonOperationError, match="expressions"):
        json_op._build_class(data)


# ----------------------------------------------------------------------
# load_operation: reading a real file
# ----------------------------------------------------------------------


def test_load_operation_reads_a_real_file(tmp_path):
    path = tmp_path / "stub.json"
    path.write_text(json.dumps(_lut_data()))
    cls = json_op.load_operation(path)
    assert cls.name == "stub_lut"


def test_load_operation_rejects_invalid_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not valid json")
    with pytest.raises(json_op.JsonOperationError, match="invalid JSON"):
        json_op.load_operation(path)


@pytest.mark.parametrize(
    "body",
    ("[" * 20_000 + "]" * 20_000, '{"a": ' + "9" * 5000 + "}"),
    ids=("deep-nesting", "over-long-integer"),
)
def test_load_operation_rejects_json_its_parser_cannot_finish(tmp_path, body):
    """Neither raises JSONDecodeError: RecursionError, then a plain ValueError."""
    path = tmp_path / "unparseable.json"
    path.write_text(body)
    with pytest.raises(json_op.JsonOperationError, match="invalid JSON"):
        json_op.load_operation(path)


def test_load_operation_rejects_a_file_that_is_not_utf8(tmp_path):
    path = tmp_path / "latin1.json"
    path.write_bytes(b'{"name": "caf\xe9"}')
    with pytest.raises(json_op.JsonOperationError, match="could not read"):
        json_op.load_operation(path)


def test_load_operation_rejects_a_non_object_top_level(tmp_path):
    path = tmp_path / "array.json"
    path.write_text("[1, 2, 3]")
    with pytest.raises(json_op.JsonOperationError):
        json_op.load_operation(path)


def test_load_operation_surfaces_a_missing_file():
    with pytest.raises(json_op.JsonOperationError):
        json_op.load_operation(Path("/no/such/file.json"))
