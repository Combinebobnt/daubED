"""The whitelisted expression grammar: what `compile_expression` refuses at
load, and what `evaluate` computes for the shapes it accepts.

**Never imports `daubed.ops.json_op`.** The interpreter is the safety-critical
half of the JSON addon data tier and is tested here in isolation, the same
reason it is a separate module rather than a section of `json_op.py`: a
failure in JSON-schema plumbing must never be able to hide a failure in the
whitelist walk, or vice versa.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.ops.expr_interpreter import (
    MAX_CONSTANT_MAGNITUDE,
    ExpressionError,
    compile_expression,
    evaluate,
)

NAMES = frozenset({"r", "g", "b", "amount"})


def _env(r=10.0, g=20.0, b=30.0, amount=5.0):
    return {
        "r": np.float64(r),
        "g": np.float64(g),
        "b": np.float64(b),
        "amount": np.float64(amount),
    }


# ----------------------------------------------------------------------
# Accepted grammar
# ----------------------------------------------------------------------


def test_basic_arithmetic_evaluates_correctly():
    tree = compile_expression("r + g - b", NAMES)
    assert float(evaluate(tree, _env(r=10, g=20, b=3))) == 27


def test_a_bare_name_evaluates_to_the_env_value():
    tree = compile_expression("r", NAMES)
    assert float(evaluate(tree, _env(r=42))) == 42


def test_unary_operators():
    assert float(evaluate(compile_expression("-r", NAMES), _env(r=5))) == -5
    assert float(evaluate(compile_expression("+r", NAMES), _env(r=5))) == 5
    assert bool(evaluate(compile_expression("not (r > g)", NAMES), _env(r=1, g=2))) is True


def test_compare_and_ifexp_pick_the_larger_value():
    tree = compile_expression("r if r > g else g", NAMES)
    assert float(evaluate(tree, _env(r=9, g=4))) == 9
    assert float(evaluate(tree, _env(r=1, g=4))) == 4


def test_chained_compare():
    """`a < b < c`, a single `Compare` node with two operators."""
    tree = compile_expression("r < g < b", NAMES)
    assert bool(evaluate(tree, _env(r=1, g=2, b=3))) is True
    assert bool(evaluate(tree, _env(r=1, g=5, b=3))) is False


@pytest.mark.parametrize(
    "source,expected",
    [
        ("abs(r - g)", 10.0),
        ("round(r / 3)", 3.0),
        ("min(r, g)", 10.0),
        ("max(r, g)", 20.0),
    ],
)
def test_allowed_calls(source, expected):
    tree = compile_expression(source, NAMES)
    assert float(evaluate(tree, _env(r=10, g=20))) == expected


def test_a_parameter_name_is_usable_the_same_as_a_channel():
    tree = compile_expression("r + amount", NAMES)
    assert float(evaluate(tree, _env(r=10, amount=7))) == 17


def test_evaluates_over_whole_arrays_not_just_scalars():
    """The same tree, one evaluation, over a batch of pixels: what lets one
    code path serve a 256-entry LUT curve and a full layer's worth of pixels."""
    tree = compile_expression("r + g", NAMES)
    env = {
        "r": np.array([1.0, 2.0, 3.0]),
        "g": np.array([10.0, 20.0, 30.0]),
        "b": np.zeros(3),
        "amount": np.float64(0),
    }
    result = evaluate(tree, env)
    np.testing.assert_array_equal(result, np.array([11.0, 22.0, 33.0]))


def test_division_by_a_literal_zero_does_not_raise():
    """`evaluate` stays in numpy space throughout, so this comes back as
    `inf` rather than `ZeroDivisionError`; clamping it into range is the
    caller's job (`json_op._expression_transform`'s `nan_to_num`), not this
    module's."""
    tree = compile_expression("r / 0", NAMES)
    with np.errstate(divide="ignore"):
        result = evaluate(tree, _env(r=5))
    assert np.isinf(float(result))


# ----------------------------------------------------------------------
# Refused at load: structurally disallowed nodes
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "source,node_name",
    [
        ("r.bit_length()", "Attribute"),
        ("(1, 2)[0]", "Subscript"),
        ("(lambda: r)()", "Lambda"),
        ("[x for x in (1, 2)]", "ListComp"),
        ("{x for x in (1, 2)}", "SetComp"),
        ("{x: x for x in (1, 2)}", "DictComp"),
        ("(x for x in (1, 2))", "GeneratorExp"),
        ("r, g", "Tuple"),
        ("f'{r}'", "JoinedStr"),
    ],
)
def test_structurally_disallowed_nodes_are_refused_and_named(source, node_name):
    with pytest.raises(ExpressionError, match=node_name):
        compile_expression(source, NAMES)


def test_boolop_and_or_are_not_in_the_whitelist():
    """`Expression, BinOp, UnaryOp, Constant, Name, Compare, IfExp, Call` is
    the whole grammar; `and`/`or` compile to `BoolOp`, which is not on that
    list, so a chained condition needs nested `IfExp` instead."""
    with pytest.raises(ExpressionError, match="BoolOp"):
        compile_expression("r > 0 and g > 0", NAMES)


def test_the_power_operator_is_refused_outright_not_clamped():
    """`2**999999999` is a denial of service on its own; the refusal fires on
    the operator alone; it does not need to inspect either operand."""
    with pytest.raises(ExpressionError, match="Pow"):
        compile_expression("2 ** 999999999", NAMES)
    with pytest.raises(ExpressionError, match="Pow"):
        compile_expression("r ** 2", NAMES)


def test_bitwise_and_floor_division_are_not_permitted():
    with pytest.raises(ExpressionError):
        compile_expression("r // g", NAMES)
    with pytest.raises(ExpressionError):
        compile_expression("r | g", NAMES)


# ----------------------------------------------------------------------
# Refused at load: names and calls, not caught by node type alone
# ----------------------------------------------------------------------


def test_a_dunder_name_is_refused_even_though_name_is_whitelisted():
    """`Name` is an allowed node type; the refusal is on the identifier, not
    the node shape, which is what stops `__class__` (reachable with no
    `Attribute` at all if it were ever bound as a variable) from slipping
    through a check that only looked at node types."""
    with pytest.raises(ExpressionError, match="Name"):
        compile_expression("__class__", NAMES)


def test_an_undeclared_name_is_refused():
    with pytest.raises(ExpressionError, match="Name"):
        compile_expression("z", NAMES)


def test_a_call_outside_the_math_set_is_refused_and_names_the_target():
    with pytest.raises(ExpressionError, match="open"):
        compile_expression("open(r)", NAMES)


def test_a_call_to_a_dunder_name_is_refused():
    with pytest.raises(ExpressionError, match="__import__"):
        compile_expression("__import__(r)", NAMES)


def test_a_call_through_a_non_name_target_is_refused():
    """`(1).__class__(2)` is a `Call` whose `func` is an `Attribute`, not a
    `Name`; the attribute violation is what's actually named, since that is
    the node the whitelist walk rejects first."""
    with pytest.raises(ExpressionError, match="Attribute"):
        compile_expression("(1).__class__(2)", NAMES)


def test_a_call_with_the_wrong_arity_is_refused():
    with pytest.raises(ExpressionError, match="min"):
        compile_expression("min(r)", NAMES)
    with pytest.raises(ExpressionError, match="abs"):
        compile_expression("abs(r, g)", NAMES)


def test_a_call_with_keyword_arguments_is_refused():
    with pytest.raises(ExpressionError, match="keyword"):
        compile_expression("round(r, ndigits=2)", NAMES)


# ----------------------------------------------------------------------
# Refused at load: constants
# ----------------------------------------------------------------------


def test_an_oversized_constant_is_refused():
    with pytest.raises(ExpressionError, match="magnitude"):
        compile_expression(f"r + {MAX_CONSTANT_MAGNITUDE + 1}", NAMES)


def test_a_constant_at_the_boundary_is_accepted():
    tree = compile_expression(f"r + {MAX_CONSTANT_MAGNITUDE}", NAMES)
    evaluate(tree, _env(r=0))  # does not raise


def test_a_string_constant_is_refused():
    with pytest.raises(ExpressionError, match="Constant"):
        compile_expression("r + 'x'", NAMES)


def test_a_bool_constant_is_refused():
    """`True`/`False` parse as `ast.Constant` with a `bool` value, and `bool`
    is a subclass of `int`; the check excludes it explicitly rather than
    letting `isinstance(value, int)` wave it through."""
    with pytest.raises(ExpressionError, match="Constant"):
        compile_expression("r if True else g", NAMES)


# ----------------------------------------------------------------------
# Syntax errors
# ----------------------------------------------------------------------


def test_a_syntax_error_is_reported_as_an_expression_error():
    with pytest.raises(ExpressionError, match="syntax"):
        compile_expression("r +", NAMES)


def test_a_statement_is_refused_rather_than_accepted_as_an_expression():
    """`ast.parse(..., mode='eval')` itself refuses anything that is not a
    single expression; `import os` is a statement, so it never reaches the
    whitelist walk at all."""
    with pytest.raises(ExpressionError):
        compile_expression("import os", NAMES)
