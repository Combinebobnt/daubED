"""`daubed/ui/dialog_memory.py`: the session store, and the registry saying
what every dialog reopens on.

The registry test is the program-wide guarantee: every `QDialog` subclass
under `daubed.ui` has a row, so a new dialog cannot ship without someone
deciding whether it remembers its last-applied values.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest
from PyQt5.QtWidgets import QDialog

import daubed.ui
from daubed.ui import dialog_memory
from daubed.ui.dialog_memory import (
    POLICY,
    DialogMemory,
    Exempt,
    Pending,
    Remembers,
    SaveQualityAnswer,
)


def _ui_dialog_classes():
    for info in pkgutil.walk_packages(daubed.ui.__path__, "daubed.ui."):
        importlib.import_module(info.name)
    found, stack = {}, [QDialog]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub.__module__.startswith("daubed.ui.") and sub.__name__ not in found:
                found[sub.__name__] = sub
            stack.append(sub)
    return found


def test_every_ui_dialog_has_a_policy_row(qapp):
    missing = sorted(set(_ui_dialog_classes()) - set(POLICY))
    assert not missing, (
        f"{missing}: add each to dialog_memory.POLICY as Remembers or Exempt")


def test_no_policy_row_names_a_dialog_that_no_longer_exists(qapp):
    stale = sorted(set(POLICY) - set(_ui_dialog_classes()))
    assert not stale


def test_every_policy_row_is_a_known_kind():
    for name, row in POLICY.items():
        assert row is Pending or isinstance(row, (Remembers, Exempt)), name
        if row is not Pending:
            text = row.where if isinstance(row, Remembers) else row.reason
            assert text.strip(), name


def test_no_dialog_is_left_pending():
    assert not sorted(name for name, row in POLICY.items() if row is Pending)


def test_recall_is_none_until_recorded_then_the_last_answer():
    memory = DialogMemory()
    assert memory.recall(dialog_memory.SAVE_JPEG) is None
    memory.record(dialog_memory.SAVE_JPEG, SaveQualityAnswer(70))
    memory.record(dialog_memory.SAVE_JPEG, SaveQualityAnswer(60))
    assert memory.recall(dialog_memory.SAVE_JPEG) == SaveQualityAnswer(60)
    assert memory.recall(dialog_memory.SAVE_AVIF) is None


def test_an_unknown_key_is_refused():
    memory = DialogMemory()
    with pytest.raises(KeyError):
        memory.record("resize_typo", object())
    with pytest.raises(KeyError):
        memory.recall("resize_typo")
