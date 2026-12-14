"""Reading the window's save prompts in a test: answer each with Save and keep
its text, then split a prompt's bulleted list of losses back into sentences.

Not a test module itself. Shared by the codec suites whose losses read the
file being saved over, where the order the sentences are listed in is part of
what is tested.
"""

from __future__ import annotations


def save_prompt_texts(monkeypatch) -> list[str]:
    """Answer the window's save prompt with Save, keeping each text it shows.
    A failed-write box lands in the same list, so it cannot abort the run."""
    from PyQt5.QtWidgets import QMessageBox

    shown = []

    def question(_parent, _title, text, *args, **kwargs):
        shown.append(text)
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(question))
    return shown


def listed_losses(text: str) -> list[str]:
    """The prompt's bulleted sentences, in the order it lists them."""
    return [item.strip() for item in text.split("• ")[1:]]
