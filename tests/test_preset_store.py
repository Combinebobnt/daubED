"""The preset store: the on-disk shape, partial values, what loading refuses
without raising, how a file is named, and that writing is atomic."""

import json
import os

import pytest

from daubed import preset_store
from daubed.core.options import ChoiceOption, IntOption, RemapOption, TextOption
from daubed.ops import OPERATIONS
from daubed.ops.gradient_map import GradientMapOperation
from daubed.preset_store import FORMAT, VERSION, PresetError

OP = "gradient_map"
FIRE = ((0, (0, 0, 0)), (41.35, (128, 0, 0)), (255, (255, 255, 0)))


class _Sharing(GradientMapOperation):
    """Gradient Map's presets, with an option of its own."""

    name = "sharing"
    presets_from = OP

    def options_schema(self):
        return (*super().options_schema(), IntOption("own", "Own", 0, 9, 1))


SHARING = {**OPERATIONS, "sharing": _Sharing}


class _LegacyMode(GradientMapOperation):
    name = "legacy_mode"
    legacy_preset_defaults = {"cell_mode": "off"}

    def options_schema(self):
        mode = ChoiceOption(
            "cell_mode", "Structure", (("off", "Off"), ("organic", "Organic")), "off"
        )
        return (*super().options_schema(), mode)


def _write(preset_dir, stem, data, operation=OP):
    folder = preset_dir / operation
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def _file(name="Fire", values=None, **overrides):
    data = {
        "format": FORMAT,
        "version": VERSION,
        "operation": OP,
        "name": name,
        "values": {"gradient": [list(s) for s in FIRE]} if values is None else values,
    }
    data.update(overrides)
    return data


def test_a_preset_round_trips(preset_dir):
    values = {"gradient": FIRE, "interpolation": "linear", "offset": 12}
    saved = preset_store.save("Fire", OP, values, preset_dir)
    assert saved.path == preset_dir / OP / "fire.json"
    presets, failures = preset_store.load_all(preset_dir, OP)
    assert failures == []
    assert presets == [saved]
    assert presets[0].values == values


def test_a_partial_preset_keeps_only_its_keys(preset_dir):
    preset_store.save("Fire", OP, {"gradient": FIRE, "made_up": 3}, preset_dir)
    (preset,) = preset_store.load_all(preset_dir, OP)[0]
    assert preset.values == {"gradient": FIRE}
    data = json.loads(preset.path.read_text(encoding="utf-8"))
    assert set(data["values"]) == {"gradient"}


def test_loading_a_legacy_preset_turns_off_a_new_mode_without_rewriting(preset_dir):
    name = _LegacyMode.name
    operations = {name: _LegacyMode}
    saved = preset_store.save("Old look", name, {"offset": 7}, preset_dir, operations)
    before = saved.path.read_bytes()
    assert json.loads(before)["values"] == {"offset": 7}
    (legacy,), failures = preset_store.load_all(preset_dir, name, operations)
    assert not failures
    operation = _LegacyMode()
    active = {**operation.options, "offset": 7, "cell_mode": "organic"}
    applied = {**active, **legacy.values}
    assert applied["cell_mode"] == "off"
    assert legacy.values == {"offset": 7, "cell_mode": "off"}
    assert not preset_store.holds(legacy, active, operation)
    assert preset_store.holds(legacy, applied, operation)
    assert saved.path.read_bytes() == before


def test_legacy_default_neither_fills_an_empty_preset_nor_replaces_an_explicit_mode(preset_dir):
    name = _LegacyMode.name
    operations = {name: _LegacyMode}
    _write(preset_dir, "empty", _file("Empty", {}, operation=name), name)
    _write(preset_dir, "unknown", _file("Unknown", {"made_up": 5}, operation=name), name)
    preset_store.save("Active", name, {"cell_mode": "organic"}, preset_dir, operations)
    presets, failures = preset_store.load_all(preset_dir, name, operations)
    assert not failures
    assert {p.name: p.values for p in presets} == {
        "Empty": {}, "Unknown": {}, "Active": {"cell_mode": "organic"}
    }
    operation = _LegacyMode()
    assert preset_store.matching(presets, operation.options, operation) is None


def test_one_bad_file_among_good_ones_is_one_failure(preset_dir):
    _write(preset_dir, "a", _file("Alpha"))
    _write(preset_dir, "b", _file("Bravo", values={"channel": "nonsense"}))
    _write(preset_dir, "c", _file("Charlie"))
    presets, failures = preset_store.load_all(preset_dir, OP)
    assert [p.name for p in presets] == ["Alpha", "Charlie"]
    assert [f.name for f in failures] == ["Bravo"]
    assert "Map by" in failures[0].reason


@pytest.mark.parametrize(
    "data, words",
    [
        ("{not json", "JSON"),
        ("[1, 2]", "object"),
        (_file(format="daubED macro"), "format"),
        (_file(version=2), "version"),
        (_file(version=True), "version"),
        (_file(name=""), "name"),
        (_file(name=7), "name"),
        (_file(values=[1]), "values"),
        (_file(values={"wrap": "false"}), "true or false"),
        (_file(values={"gradient": [[0, [0, 0, 0]]]}), "gradient"),
        # Short ids: the id lands in `PYTEST_CURRENT_TEST`, and Windows caps an
        # environment variable at 32,767 characters.
        pytest.param('{"values": {"offset": ' + "9" * 5000 + "}}", "JSON", id="huge-number"),
        pytest.param("[" * 200000, "JSON", id="deep-nesting"),
    ],
)
def test_each_malformed_shape_is_a_failure_with_its_reason(preset_dir, data, words):
    _write(preset_dir, "bad", data)
    presets, failures = preset_store.load_all(preset_dir, OP)
    assert presets == []
    assert len(failures) == 1 and words in failures[0].reason


def test_a_preset_for_another_operation_is_a_failure(preset_dir):
    _write(preset_dir, "other", _file(operation="curves"))
    presets, failures = preset_store.load_all(preset_dir, OP)
    assert presets == [] and "curves" in failures[0].reason


def test_loading_creates_no_folder(preset_dir):
    assert preset_store.load_all(preset_dir, OP) == ([], [])
    assert not preset_dir.exists()


def test_presets_sort_by_case_folded_name(preset_dir):
    for name in ("zeta", "Alpha", "beta"):
        preset_store.save(name, OP, {"offset": 1}, preset_dir)
    assert [p.name for p in preset_store.load_all(preset_dir, OP)[0]] == ["Alpha", "beta", "zeta"]


def test_saving_a_taken_name_replaces_that_preset(preset_dir):
    first = preset_store.save("Blue Fire", OP, {"offset": 1}, preset_dir)
    again = preset_store.save("blue fire", OP, {"offset": 2}, preset_dir)
    assert again.path == first.path
    (preset,) = preset_store.load_all(preset_dir, OP)[0]
    assert preset.name == "blue fire" and preset.values == {"offset": 2}


def test_a_case_folded_stem_clash_takes_the_next_suffix(preset_dir):
    _write(preset_dir, "Blue-Fire", _file("Someone else's"))
    saved = preset_store.save("Blue Fire", OP, {"offset": 1}, preset_dir)
    assert saved.stem == "blue-fire-2"
    names = {p.name for p in preset_store.load_all(preset_dir, OP)[0]}
    assert names == {"Someone else's", "Blue Fire"}


def test_a_broken_file_still_holds_its_stem(preset_dir):
    _write(preset_dir, "fire", "{broken")
    assert preset_store.save("Fire", OP, {"offset": 1}, preset_dir).stem == "fire-2"


def test_a_save_that_fails_at_the_swap_leaves_the_old_file(preset_dir, monkeypatch):
    saved = preset_store.save("Fire", OP, {"offset": 1}, preset_dir)
    before = saved.path.read_bytes()

    def dies(*_args):
        raise OSError("simulated crash at the swap")

    monkeypatch.setattr(os, "replace", dies)
    with pytest.raises(OSError):
        preset_store.save("Fire", OP, {"offset": 2}, preset_dir)
    assert saved.path.read_bytes() == before
    assert sorted(p.name for p in saved.path.parent.iterdir()) == ["fire.json"]


def test_save_refuses_an_empty_name_and_a_refused_value(preset_dir):
    with pytest.raises(PresetError):
        preset_store.save("  ", OP, {"offset": 1}, preset_dir)
    with pytest.raises(PresetError):
        preset_store.save("Fire", OP, {"channel": "nonsense"}, preset_dir)
    assert not preset_dir.exists()


def test_delete_reports_whether_there_was_a_file(preset_dir):
    saved = preset_store.save("Fire", OP, {"offset": 1}, preset_dir)
    assert preset_store.delete(saved) is True
    assert preset_store.delete(saved) is False
    assert preset_store.load_all(preset_dir, OP) == ([], [])


def test_ensure_folder_creates_it(preset_dir):
    path = preset_store.ensure_folder(preset_dir, OP)
    assert path == preset_dir / OP and path.is_dir()


def test_the_owner_follows_presets_from_and_is_otherwise_the_name_itself():
    assert preset_store.owner("sharing", SHARING) == OP
    assert preset_store.owner(OP, SHARING) == OP
    assert preset_store.owner("nothing", SHARING) == "nothing"

    class Duck:
        pass

    assert preset_store.owner("duck", {"duck": Duck}) == "duck"


def test_a_shared_folder_is_the_owners_for_load_save_and_ensure_folder(preset_dir):
    path = preset_store.ensure_folder(preset_dir, "sharing", SHARING)
    assert path == preset_dir / OP and path.is_dir()
    assert not (preset_dir / "sharing").exists()

    saved = preset_store.save("Fire", "sharing", {"offset": 3, "own": 5}, preset_dir, SHARING)
    assert saved.path == preset_dir / OP / "fire.json"
    data = json.loads(saved.path.read_text(encoding="utf-8"))
    assert data["operation"] == OP
    assert data["values"] == {"offset": 3}

    assert preset_store.load_all(preset_dir, "sharing", SHARING) == ([saved], [])
    assert preset_store.load_all(preset_dir, OP, SHARING) == ([saved], [])


def test_the_root_follows_the_environment(preset_dir, tmp_path):
    assert preset_store.preset_root() == preset_dir
    assert preset_store.preset_root({"DAUBED_PRESET_PATH": str(tmp_path / "x")}) == tmp_path / "x"


def test_matching_needs_every_held_key_equal(preset_dir):
    operation = OPERATIONS[OP]()
    fire = preset_store.save("Fire", OP, {"gradient": FIRE, "offset": 3}, preset_dir)
    preset_store.save("Empty", OP, {}, preset_dir)
    presets = preset_store.load_all(preset_dir, OP)[0]
    values = {**operation.options, "gradient": [list(s) for s in FIRE], "offset": 3}
    assert preset_store.matching(presets, values, operation) == fire
    assert preset_store.matching(presets, {**values, "offset": 4}, operation) is None
    # A key the preset does not hold may be anything.
    assert preset_store.matching(presets, {**values, "wrap": False}, operation) == fire


def test_matching_prefers_the_preset_holding_more_keys(preset_dir):
    """A gradient-only preset sorting first must not stand in for a fuller
    one holding the same gradient."""
    operation = OPERATIONS[OP]()
    preset_store.save("Fire", OP, {"gradient": FIRE}, preset_dir)
    fuller = preset_store.save("Fire offset", OP, {"gradient": FIRE, "offset": 20}, preset_dir)
    presets = preset_store.load_all(preset_dir, OP)[0]
    values = {**operation.options, "gradient": FIRE, "offset": 20}
    assert preset_store.matching(presets, values, operation) == fuller


def test_a_scatter_pool_preset_round_trips_equal(preset_dir):
    """JSON hands the pool back as lists; `PoolOption.clamp` must turn them
    back into tuples or the loaded preset differs from the saved one."""
    pool = {"indices": ((3, 2), (9, 5)), "colours": (((1, 2, 3), 4),)}
    values = {"pool": pool, "density": 30}
    saved = preset_store.save("Rubble", "scatter", values, preset_dir)
    (loaded,), failures = preset_store.load_all(preset_dir, "scatter")
    assert failures == []
    assert loaded.values == values
    assert preset_store.holds(loaded, values, OPERATIONS["scatter"]())
    assert loaded == saved


class _DataOptions(GradientMapOperation):
    name = "data_options"

    def options_schema(self):
        return (TextOption("text", "Text"), RemapOption("remap", "Row"))


def test_text_and_an_index_table_round_trip_through_a_preset(preset_dir):
    operations = {_DataOptions.name: _DataOptions}
    values = {
        "text": '"1:2=3:4", "5:6=[1,2,3]:[4,5,6]"',
        "remap": tuple(255 - i for i in range(256)),
    }
    preset_store.save("Inverse", _DataOptions.name, values, preset_dir, operations)
    (preset,), failures = preset_store.load_all(preset_dir, _DataOptions.name, operations)
    assert not failures and preset.values == values

