"""The recolour recipe store: one file per recipe, in a folder of its own."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daubed import macro_store, recipe_store
from daubed.addons import user_data_dir
from daubed.core.palette_ops import BandBounds, HueRangeBounds
from daubed.core.recolour_regions import (
    FORMAT,
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    Quick,
    Recipe,
    RecipeError,
    Region,
)
from daubed.ops.macro import MacroStep


def _recipe(name="skin", title="Skin to stone") -> Recipe:
    return Recipe(
        name,
        title,
        (
            Region(
                KIND_COLOUR,
                name="Reds",
                hue=HueRangeBounds(345, 15.5, 30, 30),
                saturation=BandBounds(20, 90, 10, 10),
                quick=Quick(hue=120, saturation=-10),
                steps=(MacroStep("posterize", {"levels": 4}),),
            ),
            Region(KIND_INDICES, first_index=16, last_index=31, enabled=False),
            Region(KIND_REST, steps=(MacroStep("invert", {}),)),
        ),
    )


def _file(root, stem, data):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{stem}.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def _valid(**overrides):
    data = {
        "format": FORMAT,
        "version": 1,
        "title": "T",
        "regions": [{"kind": "whole_image", "steps": [{"operation": "invert", "values": {}}]}],
    }
    data.update(overrides)
    return data


# Where it is.


def test_the_tests_recipe_directory_is_isolated(recipe_dir):
    """The autouse fixture is what keeps every other test out of the real
    folder, so it is pinned against the real one rather than against itself."""
    assert recipe_store.recipe_root() == recipe_dir
    real = user_data_dir(os.environ)
    assert real not in recipe_store.recipe_root().parents
    assert recipe_store.recipe_root() != recipe_store.recipe_root({})


def test_the_default_root_is_beside_the_macros(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    env = {"XDG_DATA_HOME": str(tmp_path)}
    assert recipe_store.recipe_root(env) == tmp_path / "daubED" / "recolour-recipes"
    assert recipe_store.recipe_root(env).parent == macro_store.macro_root(env).parent
    assert recipe_store.recipe_root(env) != macro_store.macro_root(env)


def test_the_override_replaces_the_default(tmp_path):
    env = {recipe_store.ENV_RECIPE_PATH: str(tmp_path / "x"), "XDG_DATA_HOME": "/nowhere"}
    assert recipe_store.recipe_root(env) == tmp_path / "x"


# Save, list, load, delete.


def test_a_recipe_survives_a_trip_through_its_file(recipe_dir):
    original = _recipe()
    path = recipe_store.save(original, recipe_dir)
    assert path == recipe_dir / "skin.json"
    assert recipe_store.load_all(recipe_dir) == ([original], [])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == FORMAT and "name" not in data


def test_a_missing_directory_is_no_recipes_and_is_not_created(recipe_dir):
    assert recipe_store.load_all(recipe_dir) == ([], [])
    assert recipe_store.existing_names(recipe_dir) == []
    assert not recipe_dir.exists()


def test_the_first_save_creates_the_directory_and_leaves_no_temp_file(recipe_dir):
    recipe_store.save(_recipe(), recipe_dir)
    assert sorted(p.name for p in recipe_dir.iterdir()) == ["skin.json"]


def test_recipes_load_in_file_name_order(recipe_dir):
    for stem in ("c", "a", "b"):
        recipe_store.save(_recipe(stem, stem.upper()), recipe_dir)
    assert [r.name for r in recipe_store.load_all(recipe_dir)[0]] == ["a", "b", "c"]


def test_saving_under_an_existing_name_replaces_it(recipe_dir):
    recipe_store.save(_recipe(title="Old"), recipe_dir)
    newer = Recipe("skin", "New", (Region(KIND_WHOLE),))
    recipe_store.save(newer, recipe_dir)
    assert recipe_store.load_all(recipe_dir)[0] == [newer]


def test_a_save_that_fails_at_the_swap_leaves_the_old_file(recipe_dir, monkeypatch):
    path = recipe_store.save(_recipe(title="Old"), recipe_dir)
    before = path.read_bytes()

    def dies(*_args):
        raise OSError("simulated crash at the swap")

    monkeypatch.setattr(os, "replace", dies)
    with pytest.raises(OSError):
        recipe_store.save(_recipe(title="New"), recipe_dir)
    assert path.read_bytes() == before
    assert sorted(p.name for p in recipe_dir.iterdir()) == ["skin.json"]


def test_delete_reports_whether_there_was_a_file(recipe_dir):
    recipe_store.save(_recipe(), recipe_dir)
    assert recipe_store.delete("skin", recipe_dir) is True
    assert recipe_store.delete("skin", recipe_dir) is False
    assert not (recipe_dir / "skin.json").exists()


def test_delete_refuses_a_name_outside_the_directory(recipe_dir, tmp_path):
    victim = tmp_path / "victim.json"
    victim.write_text("{}", encoding="utf-8")
    with pytest.raises(RecipeError):
        recipe_store.delete("../victim", recipe_dir)
    assert victim.exists()


# What does not load.


def test_a_broken_file_is_reported_with_its_reason_and_the_rest_still_load(recipe_dir):
    good = _recipe("b-good", "Good")
    recipe_store.save(good, recipe_dir)
    _file(recipe_dir, "a-not-json", "{nope")
    # json.loads raises RecursionError, not ValueError, on this.
    _file(recipe_dir, "a-too-deep", "[" * 20_000 + "]" * 20_000)
    # And a plain ValueError, not JSONDecodeError, on this.
    _file(recipe_dir, "a-too-long", '{"a": ' + "9" * 5000 + "}")
    _file(recipe_dir, "c-newer", _valid(version=2))
    _file(
        recipe_dir,
        "d-command",
        _valid(regions=[{"kind": "whole_image", "steps": [{"command": "edit-select-all"}]}]),
    )
    (recipe_dir / "e-not-utf8.json").write_bytes(b"\xff\xfe\x00")
    _file(recipe_dir, "f-bad-step", _valid(regions=[{"kind": "whole_image", "steps": [{}]}]))
    _file(recipe_dir, "ignored", "{}").rename(recipe_dir / "ignored.txt")
    _file(recipe_dir, ".hidden", "{nope")
    (recipe_dir / "a-folder.json").mkdir()

    recipes, failures = recipe_store.load_all(recipe_dir)

    assert recipes == [good]
    reasons = {failure.name: failure.reason for failure in failures}
    assert list(reasons) == [
        "a-not-json", "a-too-deep", "a-too-long", "c-newer", "d-command", "e-not-utf8",
        "f-bad-step",
    ]
    assert all(reasons.values())
    assert "version 2" in reasons["c-newer"]
    assert "step 1 is a command" in reasons["d-command"]
    assert failures[0].path == str(recipe_dir / "a-not-json.json")
    # A broken file still holds its name against a new recipe.
    assert "a-not-json" in recipe_store.existing_names(recipe_dir)


def test_a_macro_file_in_the_recipes_folder_is_refused_not_run(recipe_dir):
    """The two formats sit in sibling folders, so a file copied into the
    wrong one is the likeliest foreign file either reader will meet."""
    macro = {"format": "daubed-macro", "version": 3, "title": "M", "steps": []}
    _file(recipe_dir, "a-macro", macro)
    recipes, failures = recipe_store.load_all(recipe_dir)
    assert recipes == []
    assert "not a recolour recipe file" in failures[0].reason


# Names and titles.


def test_a_new_name_avoids_every_file_already_there(recipe_dir):
    recipe_store.save(_recipe("pass", "Pass"), recipe_dir)
    _file(recipe_dir, "pass-2", "{nope")
    assert recipe_store.new_name("Pass", recipe_dir) == "pass-3"
    assert recipe_store.new_name("Pass", Path(recipe_dir) / "absent") == "pass"


def test_the_default_title_is_the_first_free_number():
    assert recipe_store.default_title([]) == "Recipe 1"
    assert recipe_store.default_title(["Recipe 1", " recipe 2 ", "Recipe 4"]) == "Recipe 3"


def test_a_recipe_is_found_by_title_whatever_its_case():
    a, b = _recipe("a", "Skin"), _recipe("b", "Armour")
    assert recipe_store.find_by_title("  SKIN ", [a, b]) is a
    assert recipe_store.find_by_title("skin", [a, b], exclude="a") is None
    assert recipe_store.find_by_title("Skins", [a, b]) is None
