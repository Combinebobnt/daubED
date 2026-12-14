"""Where presets live on disk: one `.json` file per preset, in a folder per
operation under a user directory.

A preset is a named, **partial** set of one operation's option values. It
holds only the keys it was saved or imported with, so applying one leaves
every other option as the dialog has it: a Paint.NET gradient file that
carries nothing but a gradient must not reset Map by or Alpha. Nothing here
knows what any operation's options mean; an operation opts in through
`Operation.presets`.

**Values are judged by the same rules as a macro step**, through
`ops/macro.py`'s `resolve_value`, so a preset file and a macro file holding
the same value either both load or both refuse. A key the operation does not
declare is dropped rather than refused, since it may belong to a later build.
An operation can supply `legacy_preset_defaults` on load, so a preset made
before a feature was added can still turn it off, or use `upgrade_values`
to translate renamed options. Empty effective presets stay empty and loading
never rewrites the file.

**An operation may share another's presets** (`Operation.presets_from`):
`owner` names the one that keeps them, and `load_all`, `save` and
`ensure_folder` resolve it first, so the folder, the `operation` a file
declares and the schema that judges its values are all the owner's. A value
only the sharing operation declares is therefore not saved.

**The name lives in the file, the stem is only where it is kept.** A preset's
name is what the user typed and may hold any characters; the stem is its
slug (`Blue Fire` is `blue-fire.json`). One name is one preset, compared
case-folded: saving a name that is already taken replaces that preset's
file rather than adding a second row reading the same.

The directory layout, the env override, creation only on first save, failures
reported beside the presets that loaded and atomic writes all follow
`macro_store.py`, for its reasons. Stdlib only and Qt-free.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daubed.addons import user_data_dir
from daubed.io import atomic
from daubed.ops import OPERATIONS
from daubed.ops.macro import resolve_value, unique_name, valid_name

ENV_PRESET_PATH = "DAUBED_PRESET_PATH"

#: The `format` every preset file declares, and the only `version` understood.
FORMAT = "daubED preset"
VERSION = 1

SUFFIX = ".json"


class PresetError(ValueError):
    """A preset cannot be saved as asked: an empty name, or a value its
    option refuses. Loading never raises it; a bad file is a failure.
    `preset_name` is the name a bad file gave itself, if it got that far."""

    def __init__(self, message: str, preset_name: str = "") -> None:
        super().__init__(message)
        self.preset_name = preset_name


@dataclass(frozen=True)
class Preset:
    """One user preset. On load, `values` may also hold legacy defaults."""

    name: str
    stem: str
    path: Path
    values: dict


@dataclass(frozen=True)
class PresetLoadFailure:
    """One file in an operation's preset folder that did not load, and why.
    `name` is the one the file gave itself, or its stem if it got no further."""

    name: str
    path: str
    reason: str


def preset_root(env: Mapping[str, str] | None = None) -> Path:
    """The presets directory: `DAUBED_PRESET_PATH` if set, otherwise
    `presets/` under the per-user data directory. Not created here."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_PRESET_PATH, "")
    if override:
        return Path(override)
    return user_data_dir(environ) / "presets"


def folder(root: Path, operation: str) -> Path:
    """The folder named for `operation`, which a sharing operation's presets
    are not in: `owner` resolves that first. Not created here."""
    if not valid_name(operation):
        raise PresetError(f"{operation!r} cannot name a preset folder")
    return Path(root) / operation


def owner(operation: str, operations=OPERATIONS) -> str:
    """The operation whose presets `operation` uses: its `presets_from`, or
    itself. An addon's class need not inherit the attribute."""
    cls = operations.get(operation)
    return getattr(cls, "presets_from", "") or operation


def ensure_folder(root: Path, operation: str, operations=OPERATIONS) -> Path:
    """The folder `operation`'s presets are kept in, created if it does not
    exist yet. May raise `OSError`."""
    path = folder(root, owner(operation, operations))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _operation(operation: str, operations):
    cls = operations.get(operation)
    if cls is None:
        raise PresetError(f"{operation!r} is not an operation this program has")
    return cls()


def resolve_values(operation, raw: Mapping[str, Any], where: str) -> tuple[dict | None, str]:
    """`(values, "")` holding each key of `raw` the operation declares,
    resolved through `resolve_value`, or `(None, reason)` for the first one
    its option refuses. Unknown keys are dropped."""
    resolved = {}
    for option in operation.options_schema():
        if option.name not in raw:
            continue
        value, reason = resolve_value(option, raw[option.name], where)
        if reason:
            return None, reason
        resolved[option.name] = value
    return resolved, ""


def _read(path: Path, operation_name: str, operation) -> Preset:
    """The preset in `path`, or `PresetError` saying why it is not one."""
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError and an over-long integer.
        raise PresetError(f"not readable as JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PresetError(f"a preset file holds an object, not a {type(data).__name__}")
    if data.get("format") != FORMAT:
        raise PresetError(f"not a preset file: 'format' is {data.get('format')!r}")
    version = data.get("version")
    if isinstance(version, bool) or version != VERSION:
        raise PresetError(
            f"preset file version {version!r} is not one this build reads "
            f"(it reads version {VERSION})"
        )
    if data.get("operation") != operation_name:
        raise PresetError(f"a preset for {data.get('operation')!r}, not {operation_name!r}")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PresetError("a preset file needs a non-empty text 'name'")
    raw = data.get("values")
    if not isinstance(raw, dict):
        raise PresetError("a preset file needs a 'values' object")
    raw = getattr(operation, "upgrade_values", dict)(raw)
    where = f"Preset {name!r}"
    values, reason = resolve_values(operation, raw, where)
    defaults = getattr(operation, "legacy_preset_defaults", {})
    if values and (defaults.keys() - raw.keys()):
        values, reason = resolve_values(operation, {**defaults, **raw}, where)
    if values is None:
        raise PresetError(reason, name.strip())
    return Preset(name=name.strip(), stem=path.stem, path=path, values=values)


def _candidates(path: Path) -> list[Path]:
    """Every preset file directly in `path`. Dotfiles are skipped, which
    also keeps a save's temp file out of the list."""
    if not path.is_dir():
        return []
    return sorted(
        entry
        for entry in path.iterdir()
        if entry.suffix == SUFFIX and not entry.name.startswith(".") and entry.is_file()
    )


def load_all(
    root: Path, operation: str, operations=OPERATIONS
) -> tuple[list[Preset], list[PresetLoadFailure]]:
    """Every preset of `operation` under `root` that loads, sorted by
    case-folded name, and a failure for every file that does not, in file
    order. A missing folder is no presets, and is not created."""
    operation = owner(operation, operations)
    instance = _operation(operation, operations)
    presets: list[Preset] = []
    failures: list[PresetLoadFailure] = []
    for path in _candidates(folder(root, operation)):
        try:
            presets.append(_read(path, operation, instance))
        except (OSError, PresetError) as exc:
            name = getattr(exc, "preset_name", "") or path.stem
            failures.append(PresetLoadFailure(name=name, path=str(path), reason=str(exc)))
    presets.sort(key=lambda preset: (preset.name.casefold(), preset.stem))
    return presets, failures


def find(presets: Iterable[Preset], name: str) -> Preset | None:
    """The preset called `name`, compared case-folded, or None."""
    wanted = name.strip().casefold()
    return next((p for p in presets if p.name.casefold() == wanted), None)


def save(
    name: str,
    operation: str,
    values: Mapping[str, Any],
    root: Path,
    operations=OPERATIONS,
    *,
    known: Iterable[Preset] | None = None,
) -> Preset:
    """Write `values` as the preset `name` of `operation`, replacing the file
    of an existing preset with that name, and return the preset written. Creates
    the folder on first save. Raises `PresetError` for an empty name or a
    value its option refuses, and `OSError` if the write fails.

    `known` is the folder's presets where the caller already holds them, so
    a batch reads the folder once rather than once per preset."""
    if not isinstance(name, str) or not name.strip():
        raise PresetError("a preset needs a name")
    name = name.strip()
    operation = owner(operation, operations)
    instance = _operation(operation, operations)
    resolved, reason = resolve_values(instance, values, f"Preset {name!r}")
    if resolved is None:
        raise PresetError(reason)
    path = folder(root, operation)
    if known is None:
        known = load_all(root, operation, operations)[0]
    existing = find(known, name)
    if existing is not None:
        stem = existing.stem
    else:
        stem = unique_name(name, (entry.stem for entry in _candidates(path)))
    data = {
        "format": FORMAT,
        "version": VERSION,
        "operation": operation,
        "name": name,
        "values": resolved,
    }
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"{stem}{SUFFIX}"
    atomic.write_bytes(target, (text + "\n").encode("utf-8"))
    return Preset(name=name, stem=stem, path=target, values=resolved)


def delete(preset: Preset) -> bool:
    """Remove `preset`'s file. Returns whether there was one to remove."""
    try:
        Path(preset.path).unlink()
    except FileNotFoundError:
        return False
    return True


def holds(preset: Preset, values: Mapping[str, Any], operation) -> bool:
    """Whether every key `preset` holds matches `values`."""
    return holds_values(preset.values, values, operation)


def holds_values(held: Mapping[str, Any], values: Mapping[str, Any], operation) -> bool:
    """Compare held keys after the option's clamp. An empty set never matches."""
    options = {option.name: option for option in operation.options_schema()}
    return bool(held) and all(
        name in values
        and name in options
        and options[name].clamp(value) == options[name].clamp(values[name])
        for name, value in held.items()
    )


def matching(presets: Iterable[Preset], values: Mapping[str, Any], operation) -> Preset | None:
    """The preset `values` match that holds the most keys, the first in
    list order among equals, or None. Most keys first, so a gradient-only
    preset does not stand in for a fuller one holding the same gradient."""
    found = [preset for preset in presets if holds(preset, values, operation)]
    return max(found, key=lambda preset: len(preset.values), default=None)


__all__ = [
    "ENV_PRESET_PATH",
    "FORMAT",
    "SUFFIX",
    "VERSION",
    "Preset",
    "PresetError",
    "PresetLoadFailure",
    "delete",
    "ensure_folder",
    "find",
    "folder",
    "holds",
    "holds_values",
    "load_all",
    "matching",
    "owner",
    "preset_root",
    "resolve_values",
    "save",
]
