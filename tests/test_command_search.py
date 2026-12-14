"""Find Command's matching rule, over a hand-written table: no window, no Qt.

The rows carry literal paths and keys because `commands()` holds no menu path
(only the window's walk makes one). Orderings are asserted, never scores.
"""

from __future__ import annotations

from daubed.ui import command_registry
from daubed.ui.command_search import (
    KEYWORDS,
    Entry,
    match_spans,
    matched_keyword,
    normalise,
    rank,
)


def _entry(command_id, label, path, keys=(), tip="", enabled=True, keywords=None):
    return Entry(
        id=command_id,
        label=label,
        path=path,
        keys=tuple(keys),
        tip=tip,
        keywords=KEYWORDS.get(command_id, ()) if keywords is None else keywords,
        enabled=enabled,
        reason="" if enabled else "Needs an indexed image.",
        checked=None,
    )


ENTRIES = [
    _entry(
        "layer-merge", "Merge Layer Down", "Layers", ["Ctrl+M"],
        "Merge the layer into the one below.",
    ),
    _entry("image-make-brightmap", "Make Brightmap...", "Image", tip="Build a brightmap image."),
    _entry("effects-glow", "Glow...", "Effects > Edges", tip="A soft halo.", enabled=False),
    _entry("effects-edge_detection", "Edge Detection...", "Effects > Edges", tip="Find edges."),
    _entry("adjustments-hue_saturation", "Hue / Saturation...", "Adjustments > Colour"),
    _entry("adjustments-color_balance", "Color Balance...", "Adjustments > Tone"),
    _entry("adjustments-gray_ramp", "Gray Ramp", "Adjustments > Tone", tip="Ramp it."),
    _entry("file-open", "Open...", "File", ["Ctrl+O"], "Open an image."),
    _entry("view-grid", "Show Grid", "View", ["Ctrl+G"]),
    _entry("view-zoom-out", "Zoom Out", "View", ["Ctrl+-"]),
]


def _ids(query, entries=ENTRIES, recent=()):
    return [entry.id for entry in rank(query, entries, recent)]


def test_glow_finds_glow_first_and_brightmap_by_alias_but_not_merge_layer_down():
    found = _ids("glow")
    assert found[0] == "effects-glow"
    assert "image-make-brightmap" in found[:3]
    assert "layer-merge" not in found


def test_brightmap_finds_make_brightmap_first():
    assert _ids("brightmap")[0] == "image-make-brightmap"


def test_a_fuzzy_query_finds_runs_at_word_starts_or_three_long():
    assert _ids("brmap")[0] == "image-make-brightmap"


def test_hue_finds_hue_saturation():
    assert _ids("hue")[0] == "adjustments-hue_saturation"


def test_a_key_finds_its_command():
    assert _ids("ctrl+m")[0] == "layer-merge"


def test_a_menu_path_word_lists_that_submenu():
    found = _ids("edges")
    assert set(found[:2]) == {"effects-edge_detection", "effects-glow"}


def test_the_spelling_fold_finds_a_label_only_american_spelling():
    gray = ENTRIES[6]
    assert "grey" not in normalise(gray.path + gray.tip)
    assert _ids("grey")[0] == "adjustments-gray_ramp"
    assert _ids("colour bal")[0] == "adjustments-color_balance"


def test_a_partly_typed_spelling_keeps_matching_letter_by_letter():
    for typed in ("colo", "colou", "colour"):
        assert _ids(typed)[0] == "adjustments-color_balance", typed
    for typed in ("gr", "gre", "grey"):
        assert "adjustments-gray_ramp" in _ids(typed), typed


def test_a_key_holding_a_separator_is_found():
    assert _ids("ctrl+-")[0] == "view-zoom-out"


def test_an_unknown_word_drops_everything():
    assert _ids("glow zzqx") == []


def test_every_word_must_hit():
    assert _ids("merge layer")[0] == "layer-merge"
    assert "effects-glow" not in _ids("merge layer")


def test_an_empty_query_lists_recents_first_then_registry_order():
    found = _ids("", recent=["view-grid", "effects-glow"])
    assert found[:2] == ["view-grid", "effects-glow"]
    rest = [e.id for e in ENTRIES if e.id not in ("view-grid", "effects-glow")]
    assert found[2:] == rest


def test_disabled_only_breaks_ties():
    enabled = _entry("a-one", "Sharpen", "Effects")
    disabled = _entry("a-two", "Sharpen", "Effects", enabled=False)
    assert _ids("sharpen", [disabled, enabled]) == ["a-one", "a-two"]
    # A better match stays first however greyed it is.
    better = _entry("a-three", "Blur", "Effects", enabled=False)
    worse = _entry("a-four", "Motion Blob Filter", "Effects", keywords=("blur",))
    assert _ids("blur", [worse, better])[0] == "a-three"


def test_recency_breaks_a_score_tie():
    one = _entry("a-one", "Sharpen", "Effects")
    two = _entry("a-two", "Sharpen", "Effects")
    assert _ids("sharpen", [one, two], recent=["a-two"]) == ["a-two", "a-one"]


def test_an_alias_hit_names_its_keyword_and_a_label_hit_does_not():
    brightmap = ENTRIES[1]
    assert matched_keyword("glow", brightmap) == "glow"
    assert matched_keyword("bright", brightmap) == ""


def test_match_spans_cover_the_matched_characters():
    label = "Make Brightmap..."
    assert match_spans("bright", label) == [(5, 11)]
    assert match_spans("brmap", label) == [(5, 7), (11, 14)]
    assert match_spans("zz", label) == []
    assert match_spans("save", "Fix & Save") == [(6, 10)]


def test_every_keyword_key_is_a_command_this_build_has():
    ids = {command.id for command in command_registry.commands()}
    assert sorted(set(KEYWORDS) - ids) == []
