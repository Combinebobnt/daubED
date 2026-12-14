"""The `PoolOption` editor: one `pool_changed` per edit, none from
`show_value`, the entry bounds, and which half it shows."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.options import MAX_POOL_ENTRIES, PoolOption
from daubed.core.palette import Palette
from daubed.ops.scatter import DEFAULT_POOL
from daubed.ui import pool_field
from daubed.ui.option_fields import field_for_option
from daubed.ui.pool_field import PoolField, skipped_note, truncated_note


def _palette(n: int = 8) -> Palette:
    entries = np.zeros((n, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(n) * 10
    entries[:, 3] = 255
    entries[2, 3] = 0
    return Palette(entries=entries)


@pytest.fixture
def field(qapp):
    widget = PoolField()
    widget.show_value(DEFAULT_POOL)
    emitted: list = []
    widget.pool_changed.connect(emitted.append)
    widget.emitted = emitted
    yield widget
    widget.deleteLater()


def test_show_value_emits_nothing(field):
    field.show_value({"indices": ((3, 4),), "colours": (((1, 2, 3), 5),)})
    field.set_kind(True, _palette())
    assert field.emitted == []
    assert field._rows[0].weight.value() == 4


def test_with_no_document_the_colour_half_shows(field):
    assert field.half == "colours"
    assert field.colour_controls.isVisibleTo(field)
    assert not field.index_controls.isVisibleTo(field)
    assert [row.label.text() for row in field._rows] == ["#000000", "#FFFFFF"]


def test_set_kind_switches_halves_and_swatches_follow_the_palette(field):
    palette = _palette()
    field.set_kind(True, palette)
    assert field.half == "indices"
    assert field.index_controls.isVisibleTo(field)
    assert [row.label.text() for row in field._rows] == ["Index 0", "Index 4"]
    assert field._rows[1].swatch.rgba == tuple(int(c) for c in palette.entries[4])


def test_a_weight_step_emits_once_and_keeps_the_hidden_half(field):
    field._rows[1].weight.stepUp()
    assert len(field.emitted) == 1
    assert field.emitted[0]["colours"][1] == ((255, 255, 255), 2)
    assert field.emitted[0]["indices"] == DEFAULT_POOL["indices"]


def test_remove_emits_once_and_is_disabled_at_one_entry(field):
    field._rows[0].remove.click()
    assert len(field.emitted) == 1
    assert field.emitted[0]["colours"] == (((255, 255, 255), 1),)
    assert len(field._rows) == 1
    assert not field._rows[0].remove.isEnabled()


def test_add_run_emits_once_and_a_single_index_is_a_run_of_one(field):
    field.set_kind(True, _palette())
    field.run_start.setValue(6)
    field.run_end.setValue(6)
    field.add_run_button.click()
    assert len(field.emitted) == 1
    assert field.emitted[0]["indices"] == ((0, 1), (4, 1), (6, 1))


def test_add_run_truncates_at_the_cap_with_a_note(field):
    field.set_kind(True, _palette())
    field.run_start.setValue(0)
    field.run_end.setValue(255)
    field.add_run_button.click()
    (value,) = field.emitted
    assert len(value["indices"]) == MAX_POOL_ENTRIES
    assert field.note.text().endswith(truncated_note(MAX_POOL_ENTRIES - 2))
    assert not field.add_run_button.isEnabled()


def test_add_colour_drops_alpha_and_cancel_adds_nothing(field, monkeypatch):
    answers = iter([None, (9, 8, 7, 0)])
    monkeypatch.setattr(pool_field, "ask_colour", lambda *_a, **_k: next(answers))
    field.add_colour_button.click()
    assert field.emitted == []
    field.add_colour_button.click()
    assert field.emitted[0]["colours"][-1] == ((9, 8, 7), 1)


def test_out_of_range_and_alpha_zero_entries_are_marked(field):
    field.show_value({"indices": ((2, 1), (8, 1), (30, 1)), "colours": DEFAULT_POOL["colours"]})
    field.set_kind(True, _palette())
    assert field._rows[0].swatch.rgba[3] == 0
    assert field._rows[1].swatch.rgba is None
    assert field._rows[2].swatch.rgba is None
    assert field.note.text() == skipped_note(2)


def test_field_for_option_wires_the_pool_field(qapp):
    option = PoolOption("pool", "Colours", DEFAULT_POOL)
    seen: list = []
    widget = field_for_option(option, DEFAULT_POOL, seen.append)
    assert isinstance(widget, PoolField)
    widget._rows[0].weight.stepUp()
    assert len(seen) == 1
    widget.deleteLater()
