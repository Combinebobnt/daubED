"""A whitelisted arithmetic expression: parsed, validated, evaluated, and never
handed to Python's own evaluator.

**The safety story rests on the grammar's size, not on filtering the real
language.** `Attribute`, `Subscript`, `Lambda`, comprehensions and every other
node not named in `_validate` below are refused at load, and refusal is total:
there is no partial support, no attempt to sanitise an `Attribute` into
something safe. `eval`/`compile` never appear anywhere in this module. A
validated tree is walked node by node in `evaluate` with a hand-written
dispatch, so there is no route through Python's own `__class__`/`__mro__`/
`__subclasses__` escape chain: that chain needs the real evaluator to reach
attribute access at all, and this interpreter has no branch that performs one.

**`**` (`ast.Pow`) is refused outright, not clamped.** A single `2**999999999`
is a denial of service on its own, cheaper to reject than to bound after the
fact. Numeric constants are bounded for the same reason: unlike `Pow`, a
literal alone cannot blow up, but bounding costs nothing and closes the class.

Every value flows through `numpy.float64` (scalars and arrays alike), which is
what lets one code path serve a whole-palette LUT curve and a per-pixel
expression without a type switch, and what makes division by a literal zero
come back as `inf`/`nan` instead of raising `ZeroDivisionError`. `evaluate`
does not do that clamping itself: the caller building an `RgbTransform` clips
and casts to `uint8` once, over the whole result.
"""

from __future__ import annotations

import ast
from typing import Any, Mapping

import numpy as np

#: The only names a `Call` may target. Each maps to the numpy ufunc that
#: implements it and the exact argument count `_validate` requires, so an
#: arity mismatch is refused at load rather than raising deep inside `apply`.
ALLOWED_CALLS: Mapping[str, tuple[Any, int]] = {
    "abs": (np.abs, 1),
    "round": (np.round, 1),
    "min": (np.minimum, 2),
    "max": (np.maximum, 2),
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Not)
_ALLOWED_CMPOPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)

#: A pixel channel is 0..255 and every declared parameter here is a small
#: int; nothing an adjustment expression legitimately needs is anywhere near
#: this, so a constant past it is refused rather than accepted and clamped.
MAX_CONSTANT_MAGNITUDE = 1_000_000


class ExpressionError(ValueError):
    """An expression string that does not parse into the whitelisted grammar.

    Raised at load (`compile_expression`), never at `evaluate` time: by the
    point a tree reaches `evaluate` it has already been walked and accepted,
    so anything `evaluate` cannot handle is this module's own bug, not
    untrusted input.
    """


def _node_name(node: ast.AST) -> str:
    return type(node).__name__


def _validate_constant(node: ast.Constant) -> None:
    value = node.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExpressionError(
            f"disallowed node: Constant of type {type(value).__name__} "
            "(only int and float literals are permitted)"
        )
    if abs(value) > MAX_CONSTANT_MAGNITUDE:
        raise ExpressionError(
            f"disallowed node: Constant {value!r} exceeds the permitted "
            f"magnitude of {MAX_CONSTANT_MAGNITUDE}"
        )


def _validate_call(node: ast.Call, names: frozenset[str]) -> None:
    if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_CALLS:
        target = node.func.id if isinstance(node.func, ast.Name) else _node_name(node.func)
        raise ExpressionError(
            f"disallowed node: Call to {target!r} is not in the allowed "
            "math-function set (abs, round, min, max)"
        )
    if node.keywords:
        raise ExpressionError(
            f"disallowed node: Call to {node.func.id!r} with keyword arguments"
        )
    _, arity = ALLOWED_CALLS[node.func.id]
    if len(node.args) != arity:
        raise ExpressionError(
            f"disallowed node: Call to {node.func.id!r} needs exactly "
            f"{arity} argument(s), got {len(node.args)}"
        )
    for arg in node.args:
        _validate(arg, names)


def _validate(node: ast.AST, names: frozenset[str]) -> None:
    """Refuse anything outside the enumerated grammar, naming the node.

    `Expression, BinOp, UnaryOp, Constant, Name, Compare, IfExp` and `Call`
    (restricted to `ALLOWED_CALLS`) are the whole set. Everything else,
    including `Attribute`, `Subscript`, `Lambda` and every comprehension
    form, falls through to the final `raise` below with its own type name.
    """
    if isinstance(node, ast.Expression):
        _validate(node.body, names)
    elif isinstance(node, ast.Constant):
        _validate_constant(node)
    elif isinstance(node, ast.Name):
        if node.id not in names:
            raise ExpressionError(
                f"disallowed node: Name {node.id!r} is not a declared "
                "variable or parameter"
            )
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ExpressionError(
                f"disallowed node: BinOp operator {_node_name(node.op)} "
                "is not permitted"
            )
        _validate(node.left, names)
        _validate(node.right, names)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise ExpressionError(
                f"disallowed node: UnaryOp operator {_node_name(node.op)} "
                "is not permitted"
            )
        _validate(node.operand, names)
    elif isinstance(node, ast.Compare):
        for op in node.ops:
            if not isinstance(op, _ALLOWED_CMPOPS):
                raise ExpressionError(
                    f"disallowed node: Compare operator {_node_name(op)} "
                    "is not permitted"
                )
        _validate(node.left, names)
        for comparator in node.comparators:
            _validate(comparator, names)
    elif isinstance(node, ast.IfExp):
        _validate(node.test, names)
        _validate(node.body, names)
        _validate(node.orelse, names)
    elif isinstance(node, ast.Call):
        _validate_call(node, names)
    else:
        raise ExpressionError(f"disallowed node: {_node_name(node)}")


def compile_expression(source: str, names: frozenset[str]) -> ast.Expression:
    """Parse `source` and refuse it unless every node is in the whitelist.

    `ast.parse(..., mode="eval")` is the only place this module (or anything
    it calls) touches Python's own parser; nothing here ever calls `eval` or
    `compile`. `names` is the closed set of identifiers the expression may
    reference (`r`, `g`, `b` plus whatever parameters the operation declares),
    and a `Name` outside it, dunder or otherwise, is refused the same way an
    `Attribute` is: by not being in the grammar this interpreter accepts.
    """
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid expression syntax: {exc}") from exc
    _validate(tree, names)
    return tree


def evaluate(node: ast.AST, env: Mapping[str, Any]):
    """Walk a tree `compile_expression` already accepted, and return a value.

    Every leaf value in `env` is expected to be `numpy.float64` or an array
    of it, so every operator below is a numpy operation and never a bare
    Python one: that is what makes a comparison or an `IfExp` work the same
    way whether it is evaluated once for a LUT entry or once for an entire
    layer's worth of pixels at a time.
    """
    if isinstance(node, ast.Expression):
        return evaluate(node.body, env)
    if isinstance(node, ast.Constant):
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp):
        left = evaluate(node.left, env)
        right = evaluate(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        return left % right  # ast.Mod, the only remaining allowed BinOp.
    if isinstance(node, ast.UnaryOp):
        operand = evaluate(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        return np.logical_not(operand)  # ast.Not.
    if isinstance(node, ast.Compare):
        left = evaluate(node.left, env)
        result = None
        for op, comparator in zip(node.ops, node.comparators):
            right = evaluate(comparator, env)
            piece = _compare(op, left, right)
            result = piece if result is None else np.logical_and(result, piece)
            left = right
        return result
    if isinstance(node, ast.IfExp):
        test = evaluate(node.test, env)
        body = evaluate(node.body, env)
        orelse = evaluate(node.orelse, env)
        return np.where(test, body, orelse)
    if isinstance(node, ast.Call):
        func, _arity = ALLOWED_CALLS[node.func.id]
        args = [evaluate(arg, env) for arg in node.args]
        return func(*args)
    raise ExpressionError(
        f"internal: {_node_name(node)} reached evaluate() unvalidated"
    )


def _compare(op: ast.cmpop, left, right):
    if isinstance(op, ast.Lt):
        return left < right
    if isinstance(op, ast.LtE):
        return left <= right
    if isinstance(op, ast.Gt):
        return left > right
    if isinstance(op, ast.GtE):
        return left >= right
    if isinstance(op, ast.Eq):
        return left == right
    return left != right  # ast.NotEq, the only remaining allowed cmpop.


__all__ = [
    "ALLOWED_CALLS",
    "MAX_CONSTANT_MAGNITUDE",
    "ExpressionError",
    "compile_expression",
    "evaluate",
]
