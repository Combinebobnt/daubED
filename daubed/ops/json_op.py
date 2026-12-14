"""Parsing a `.json` addon unit into an `Operation`, without importing or
executing anything.

Two shapes, distinguished by `"kind"`:

- `"lut"`: per-channel control points, interpolated once at load time into a
  256-entry lookup table. Pure data, no expression grammar involved, so this
  half is safe by construction.
- `"expression"`: per-channel arithmetic over `r`, `g`, `b` and whatever
  parameters `"parameters"` declares, compiled by
  `expr_interpreter.compile_expression` at load time and evaluated by
  `expr_interpreter.evaluate` on every `apply`. **The interpreter is a
  separate module on purpose**: the whitelist walk and the tree-walking
  evaluator are the safety-critical code, and keeping them out of this file
  means reviewing them does not require reading JSON-schema plumbing too.
  Every parameter value is coerced through `float()` before it reaches the
  evaluator, since `r`/`g`/`b` are always numeric; a `ChoiceOption` used this
  way needs numeric-looking choice values, or `apply` raises a plain
  `ValueError` rather than silently misbehaving.

Either shape ends up as `palette_space.RgbTransform`, so `apply` reduces to
the same `apply_rgb_transform` call the two builtin operations use: palette
space on an indexed document, pixel space (honouring the selection) on a
truecolour one, alpha never touched either way.

**A parsed operation is a class, not an instance**, matching how
`daubed.ops.OPERATION_REGISTRY` already holds `InvertOperation` and
`BrightnessContrastOperation`: the window instantiates it once per name and
keeps that instance, the same as any builtin.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from daubed.core.icon_names import ADDON_ICON_PREFIX, check_addon_icon_file
from daubed.core.options import ChoiceOption, IntOption, Option, slider_expected
from daubed.core.tone_curve import build_lut
from daubed.ops.base import (
    MENU_ADJUSTMENTS,
    MENU_EFFECTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.expr_interpreter import compile_expression, evaluate
from daubed.ops.palette_space import (
    RgbTransform,
    apply_rgb_transform,
    lut_transform,
    refuse_indexed_selection,
)

_VALID_MENUS = (MENU_ADJUSTMENTS, MENU_EFFECTS)
_CHANNELS = ("r", "g", "b")


class JsonOperationError(ValueError):
    """A `.json` addon unit that does not describe a valid operation.

    Raised at load, alongside `expr_interpreter.ExpressionError` (a sibling,
    not a subclass, so `load_operation`'s caller catches `Exception` the same
    way it already does for a raising `.py` import): a malformed JSON
    operation is a load-time refusal, never a runtime one.
    """


def _require_str(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise JsonOperationError(f"{key!r} must be a non-empty string")
    return value


def _require_dict(data: Any, what: str) -> dict:
    if not isinstance(data, dict):
        raise JsonOperationError(f"{what} must be a JSON object")
    return data


# ----------------------------------------------------------------------
# LUT / curve shape
# ----------------------------------------------------------------------


def _build_lut(points: Any) -> np.ndarray:
    """One channel's 256-entry table, linearly interpolated between control
    points and held flat before the first and after the last (`numpy.interp`'s
    own extrapolation), then rounded and clamped to `uint8`.

    Validated here, interpolated by `core/tone_curve.build_lut`. The split is
    on purpose: the messages below are part of the `.json` addon format's
    contract with its authors, and the arithmetic is shared with the Curves
    adjustment."""
    if not isinstance(points, list) or not points:
        raise JsonOperationError("a LUT channel needs a non-empty list of control points")
    xs: list[int] = []
    ys: list[int] = []
    for point in points:
        if not (isinstance(point, list) and len(point) == 2):
            raise JsonOperationError(f"a control point must be [x, y]: {point!r}")
        x, y = point
        is_plain_int = (
            isinstance(x, int)
            and isinstance(y, int)
            and not isinstance(x, bool)
            and not isinstance(y, bool)
        )
        if not is_plain_int or not (0 <= x <= 255) or not (0 <= y <= 255):
            raise JsonOperationError(
                f"control point values must be integers in 0..255: {point!r}"
            )
        xs.append(x)
        ys.append(y)
    if xs != sorted(xs) or len(set(xs)) != len(xs):
        raise JsonOperationError("control points must be sorted by x with no duplicate x")
    # The arithmetic lives in `core/tone_curve.py`, which the Curves
    # adjustment shares. The checks above stay here because their exact
    # wording is what a `.json` addon author reads and what
    # `tests/test_json_op.py` asserts; only the interpolation is delegated.
    # **`"line"`, pinned**: switching the JSON tier to a spline would
    # silently change the output of every addon already written against it.
    return build_lut(tuple(zip(xs, ys)), "line")


def _lut_channels(data: dict) -> dict[str, np.ndarray]:
    channels = data.get("channels")
    if channels is None:
        points = data.get("points")
        if points is None:
            raise JsonOperationError(
                "a 'lut' operation needs 'channels' (per-channel control "
                "points) or 'points' (one curve applied to all three)"
            )
        lut = _build_lut(points)
        return {channel: lut for channel in _CHANNELS}
    channels = _require_dict(channels, "'channels'")
    result: dict[str, np.ndarray] = {}
    for channel in _CHANNELS:
        if channel not in channels:
            raise JsonOperationError(f"'channels' is missing {channel!r}")
        result[channel] = _build_lut(channels[channel])
    return result


def _lut_transform(luts: dict[str, np.ndarray]) -> RgbTransform:
    """The three named tables stacked into the `(3, 256)` shape
    `palette_space.lut_transform` takes.

    A dict keyed by channel name is the shape the JSON tier parses into, and
    the shared helper takes an array, so the stacking is the whole of what is
    left here. There is exactly one gather in the program: two would be two
    chances to transpose a channel, and a transposed gather looks like a
    plausible colour effect rather than like a bug.
    """
    return lut_transform(np.stack([luts["r"], luts["g"], luts["b"]]))


# ----------------------------------------------------------------------
# Expression shape
# ----------------------------------------------------------------------


def _parse_option(entry: Any) -> Option:
    entry = _require_dict(entry, "a parameter")
    kind = entry.get("type")
    name = _require_str(entry, "name")
    label = str(entry.get("label", name))
    tip = entry.get("tip", "")
    if not isinstance(tip, str):
        raise JsonOperationError(f"parameter {name!r} has a non-string 'tip'")
    if kind == "int":
        try:
            minimum = int(entry["minimum"])
            maximum = int(entry["maximum"])
            default = int(entry["default"])
        except (KeyError, TypeError, ValueError) as exc:
            raise JsonOperationError(
                f"int parameter {name!r} needs integer 'minimum', 'maximum' "
                "and 'default'"
            ) from exc
        option = IntOption(
            name=name, label=label, minimum=minimum, maximum=maximum, default=default, tip=tip
        )
        # Derived from the parsed bounds, never from a "slider" key,
        # so the slider rule reaches addons without exposing a new key.
        return replace(option, slider=slider_expected(option))
    if kind == "choice":
        choices = entry.get("choices")
        if not isinstance(choices, list) or not choices:
            raise JsonOperationError(
                f"choice parameter {name!r} needs a non-empty 'choices' list"
            )
        pairs = tuple((str(choice[0]), str(choice[1])) for choice in choices)
        default = str(entry.get("default", pairs[0][0]))
        return ChoiceOption(name=name, label=label, choices=pairs, default=default, tip=tip)
    # Deliberately no 'index', 'colour' or 'bool' branch: every new option
    # type is new surface an untrusted .json file could drive, and only
    # 'int' and 'choice' have been reviewed for that. An unrecognised type
    # name falls through to the refusal below rather than being silently
    # accepted.
    raise JsonOperationError(f"parameter {name!r} has unknown 'type' {kind!r}")


def _parse_parameters(data: dict) -> tuple[Option, ...]:
    raw = data.get("parameters", [])
    if not isinstance(raw, list):
        raise JsonOperationError("'parameters' must be a list")
    options = tuple(_parse_option(entry) for entry in raw)
    names = [option.name for option in options]
    if len(names) != len(set(names)):
        raise JsonOperationError("parameter names must be unique")
    for reserved in _CHANNELS:
        if reserved in names:
            raise JsonOperationError(
                f"parameter name {reserved!r} collides with the pixel "
                "channel of the same name"
            )
    return options


def _compile_expressions(data: dict, parameter_names: frozenset[str]) -> dict[str, Any]:
    expressions = data.get("expressions")
    expressions = _require_dict(expressions, "'expressions'") if expressions is not None else {}
    variable_names = parameter_names | frozenset(_CHANNELS)
    compiled: dict[str, Any] = {}
    for channel in _CHANNELS:
        source = expressions.get(channel, channel)
        if not isinstance(source, str) or not source.strip():
            raise JsonOperationError(f"expressions[{channel!r}] must be a non-empty string")
        compiled[channel] = compile_expression(source, variable_names)
    return compiled


def _resolved(options: tuple[Option, ...], values: dict[str, Any]) -> dict[str, Any]:
    """Every declared parameter's value, defaulted when missing and clamped
    into its range. Shared by the preview and `apply`, so an out-of-range
    value a dialog hands over is clamped the same way on both."""
    return {
        option.name: option.clamp(values.get(option.name, option.default))
        for option in options
    }


def _expression_transform(compiled: dict[str, Any], values: dict[str, Any]) -> RgbTransform:
    """One `RgbTransform`, closing over the parameter values `apply` was
    called with. Built fresh per call, the same as
    `brightness_contrast.adjust`'s `functools.partial`: values arrive through
    `apply(document, values)`, never at parse time."""

    def transform(rgb: np.ndarray) -> np.ndarray:
        r = rgb[..., 0].astype(np.float64)
        g = rgb[..., 1].astype(np.float64)
        b = rgb[..., 2].astype(np.float64)
        env = {"r": r, "g": g, "b": b}
        for name, value in values.items():
            env[name] = np.float64(value)
        out = np.empty_like(rgb)
        with np.errstate(divide="ignore", invalid="ignore"):
            for index, channel in enumerate(_CHANNELS):
                result = np.asarray(evaluate(compiled[channel], env), dtype=np.float64)
                result = np.nan_to_num(result, nan=0.0, posinf=255.0, neginf=0.0)
                result = np.broadcast_to(result, r.shape)
                out[..., index] = np.clip(np.round(result), 0, 255).astype(np.uint8)
        return out

    return transform


# ----------------------------------------------------------------------
# Building the class
# ----------------------------------------------------------------------


def _parse_icon(data: dict, base_dir: Path | None) -> str:
    """The `"icon"` key as the string `Operation.icon` holds.

    A value naming a file (a `/` in it, or a `.png` ending) is a PNG path
    relative to the `.json` file's own directory, and comes back as
    `addon:<absolute path>`. Anything else is an icon name, passed through
    unchecked: `OperationRegistry.register` is the one place an unknown name
    is refused, for this shape and for a `.py` addon alike.

    **The file has to stay inside that directory**, after symlinks are
    followed: a data addon is never asked about before it loads, so it gets
    no way to make the program open a file of the user's it did not ship.
    """
    icon = data.get("icon", "")
    if not isinstance(icon, str):
        raise JsonOperationError(f"'icon' must be a string, not {icon!r}")
    icon = icon.strip()
    if icon.startswith(ADDON_ICON_PREFIX):
        raise JsonOperationError(
            f"'icon' {icon!r} may not use the {ADDON_ICON_PREFIX!r} prefix: "
            "name the PNG by its path relative to this .json file instead"
        )
    if "/" not in icon and "\\" not in icon and not icon.lower().endswith(".png"):
        return icon
    if not icon.lower().endswith(".png"):
        raise JsonOperationError(f"'icon' {icon!r} names a file, which must be a .png")
    if base_dir is None:
        raise JsonOperationError(
            f"'icon' {icon!r} names a file, which only a .json file read from "
            "disk can do: there is no folder to find it in"
        )
    if Path(icon).is_absolute():
        raise JsonOperationError(
            f"'icon' {icon!r} must be a path relative to the .json file, not an "
            "absolute one"
        )
    folder = base_dir.resolve()
    resolved = (folder / icon).resolve()
    if not resolved.is_relative_to(folder):
        raise JsonOperationError(
            f"'icon' {icon!r} leads outside the folder the .json file is in"
        )
    try:
        check_addon_icon_file(resolved)
    except ValueError as exc:
        raise JsonOperationError(f"'icon' {icon!r}: {exc}") from exc
    return ADDON_ICON_PREFIX + str(resolved)


def _build_class(data: dict, base_dir: Path | None = None) -> type[Operation]:
    """The `Operation` class `data` describes. `base_dir` is the folder a
    relative `"icon"` path is read from; with none, a file icon is refused."""
    data = _require_dict(data, "the operation")
    name = _require_str(data, "name")
    title = _require_str(data, "title")
    status_tip = _require_str(data, "status_tip")
    menu = data.get("menu", MENU_ADJUSTMENTS)
    if menu not in _VALID_MENUS:
        raise JsonOperationError(f"'menu' must be one of {_VALID_MENUS}, not {menu!r}")
    # Optional, and any string: a label no builtin uses opens a new submenu.
    category = data.get("category", "")
    if not isinstance(category, str):
        raise JsonOperationError(f"'category' must be a string, not {category!r}")
    category = category.strip()
    icon = _parse_icon(data, base_dir)
    kind = data.get("kind")

    if kind == "lut":
        luts = _lut_channels(data)
        options: tuple[Option, ...] = ()

        def preview_transform(self, values, document) -> RgbTransform:
            return _lut_transform(luts)

    elif kind == "expression":
        options = _parse_parameters(data)
        parameter_names = frozenset(option.name for option in options)
        compiled = _compile_expressions(data, parameter_names)

        def preview_transform(self, values, document) -> RgbTransform:
            return _expression_transform(compiled, _resolved(options, values))

    else:
        raise JsonOperationError(f"'kind' must be 'lut' or 'expression', not {kind!r}")

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        return apply_rgb_transform(document, transform, description=title)

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def options_schema(self) -> tuple[Option, ...]:
        return options

    namespace = {
        "name": name,
        "title": title,
        "menu": menu,
        "category": category,
        "icon": icon,
        "status_tip": status_tip,
        "writes": WRITES_PALETTE_ON_INDEXED,
        "availability": availability,
        "apply": apply,
        "preview_transform": preview_transform,
        "options_schema": options_schema,
    }
    return type(f"JsonOperation_{name}", (Operation,), namespace)


def load_operation(path: Path) -> type[Operation]:
    """Read, parse and build the `Operation` class described by `path`.

    Every failure is a `JsonOperationError` or an `expr_interpreter.ExpressionError`,
    so the loader's caller can catch `Exception` and treat a data-addon
    failure the same way it already treats a raising `.py` import: catch,
    roll back, report.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise JsonOperationError(f"could not read {path.name}: {exc}") from exc
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise JsonOperationError(f"invalid JSON in {path.name}: {exc}") from exc
    return _build_class(data, path.parent)


__all__ = ["JsonOperationError", "load_operation"]
