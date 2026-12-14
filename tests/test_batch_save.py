"""File > Save Batch As: the window side, with every modal patched."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QDialog, QMessageBox

from daubed.io import formats, jpeg_doc, png_doc
from daubed.save_losses import batch_losses_message
from daubed.ui import command_registry, main_window, prompts
from daubed.ui.settings import BatchSaveFields, WindowSettings
from tests.test_main_window import _dirty_pixels, _float_a_piece, _indexed_document


@pytest.fixture
def sample_png(tmp_path):
    path = tmp_path / "sample.png"
    png_doc.save(_indexed_document(), path)
    return path


@pytest.fixture
def settings(tmp_path):
    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


@pytest.fixture
def persistent_window(qapp, settings, prompt):
    from tests.qt_teardown import dispose

    win = main_window.MainWindow(settings=settings)
    yield win
    prompt.answer = prompts.Decision.DISCARD
    win.close()
    dispose(qapp, win)


#: Taken before the autouse `boxes` fixture patches them, to test the real ones.
REAL_CONFIRM_REPLACE_MANY = prompts.confirm_replace_many
REAL_SHOW_BATCH_PROBLEMS = prompts.show_batch_problems


class _Driver:
    """Stands in for `exec_` on the real dialog: set fields, then accept if
    OK is enabled."""

    def __init__(self):
        self.pattern = "TROO{A}1"
        self.folder = None
        self.format = None
        self.letter = None
        self.all_images = False
        self.dialogs = []
        self.ok_was_enabled = None

    def run(self, dialog):
        self.dialogs.append(dialog)
        if self.all_images:
            dialog.all_radio.setChecked(True)
        dialog.pattern_edit.setText(self.pattern)
        if self.letter is not None:
            dialog.letter_start.setCurrentText(self.letter)
        if self.folder is not None:
            dialog.folder_edit.setText(str(self.folder))
        if self.format is not None:
            dialog.format_combo.setCurrentIndex(dialog.format_combo.findData(self.format))
        self.ok_was_enabled = dialog.ok_button.isEnabled()
        return QDialog.Accepted if self.ok_was_enabled else QDialog.Rejected


@pytest.fixture
def batch(monkeypatch, tmp_path):
    driver = _Driver()
    driver.folder = tmp_path / "out"
    driver.folder.mkdir()
    real = main_window.BatchSaveDialog

    class Driven(real):
        def exec_(self):
            return driver.run(self)

    monkeypatch.setattr(main_window, "BatchSaveDialog", Driven)
    return driver


@pytest.fixture(autouse=True)
def boxes(monkeypatch):
    seen = {"replace": [], "problems": [], "question": []}
    answers = {"replace": True, "question": QMessageBox.Save}

    def replace(parent, names):
        seen["replace"].append(list(names))
        return answers["replace"]

    def problems(parent, text):
        seen["problems"].append(text)

    def question(parent, title, text, *args):
        seen["question"].append(text)
        return answers["question"]

    monkeypatch.setattr(prompts, "confirm_replace_many", replace)
    monkeypatch.setattr(prompts, "show_batch_problems", problems)
    monkeypatch.setattr(main_window.QMessageBox, "question", staticmethod(question))
    seen["answers"] = answers
    return seen


def _three(window, sample_png, tmp_path):
    paths = [sample_png]
    for stem in ("second", "third"):
        path = tmp_path / f"{stem}.png"
        path.write_bytes(sample_png.read_bytes())
        paths.append(path)
    for path in paths:
        window.load_path(path)
        _dirty_pixels(window)
    return paths


def _select(window, *indices):
    docset = window._docset
    window.activate_document(indices[0])
    docset.select_only(docset[indices[0]].uid)
    for index in indices[1:]:
        docset.toggle_selected(docset[index].uid)


def test_three_dirty_images_are_written_moved_and_clean(
    window, sample_png, tmp_path, batch
):
    _three(window, sample_png, tmp_path)
    batch.all_images = True

    window.save_batch_as()

    out = batch.folder.resolve()
    names = ["TROOA1.png", "TROOB1.png", "TROOC1.png"]
    assert sorted(p.name for p in out.iterdir()) == names
    for entry, name in zip(window._docset, names):
        assert entry.path == out / name
        assert entry.document.history.is_clean
        assert window._docset.display_name(entry) == name
        assert png_doc.load(out / name).layers[0].pixels[0, 0] == 1
    assert window._docset.active_index == 2
    assert window.status_message == "Saved 3 images"


def test_the_selection_scope_writes_only_the_selected_two(
    window, sample_png, tmp_path, batch
):
    _three(window, sample_png, tmp_path)
    _select(window, 0, 2)

    window.save_batch_as()

    assert batch.dialogs[0].selected_radio.isChecked()
    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.png", "TROOB1.png"]
    assert window._docset[1].path == tmp_path / "second.png"


def test_name_pattern_uses_a_hinted_stem_without_its_display_number(window, batch):
    for stem in ("TROOA1", "TROOB1", "TROOA1"):
        window._adopt_document(_indexed_document(), None, append=True, name_hint=stem)
    _select(window, 0, 1)
    assert window._docset.display_name(window._docset.active) == "TROOA1 (1)"
    batch.pattern = "{name}"

    window.save_batch_as()

    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.png", "TROOB1.png"]
    assert window._docset[2].path is None


def test_generated_brightmaps_export_as_named_greyscale_pngs(
    window, sample_png, tmp_path, batch, monkeypatch,
):
    native = sample_png.read_bytes()
    paths = [tmp_path / "TROOA1.png", tmp_path / "TROOB1.png"]
    for path in paths:
        path.write_bytes(native)
        window.load_path(path)
    _select(window, 0, 1)
    monkeypatch.setattr(main_window.BrightmapDialog, "exec_", lambda self: QDialog.Accepted)
    window.make_brightmap()
    batch.pattern = "{name}"

    window.save_batch_as()

    assert batch.dialogs[0].selected_radio.isChecked()
    assert sorted(p.name for p in batch.folder.iterdir()) == sorted(p.name for p in paths)
    for path in paths:
        saved = png_doc.load(batch.folder / path.name)
        assert (saved.source.color_type, saved.source.bit_depth) == (0, 8)
        assert path.read_bytes() == native


def test_a_collapsed_groups_hidden_member_is_not_offered(
    window, sample_png, tmp_path, batch
):
    paths = _three(window, sample_png, tmp_path)
    window.document_groups.add("g", [paths[1]])
    window.document_groups.set_collapsed("g", True)
    window.activate_document(0)
    batch.all_images = True

    window.save_batch_as()

    dialog = batch.dialogs[0]
    assert dialog.all_radio.text().endswith("(2)")
    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.png", "TROOB1.png"]


def test_a_grouped_image_keeps_its_group_under_its_new_path(
    window, sample_png, tmp_path, batch
):
    paths = _three(window, sample_png, tmp_path)
    window.document_groups.add("g", [paths[0]])
    batch.all_images = True

    window.save_batch_as()

    group = window.document_groups["g"]
    assert group.paths == [(batch.folder / "TROOA1.png").resolve()]


def test_a_floating_piece_on_the_first_image_is_in_its_file(
    window, sample_png, tmp_path, batch
):
    """The positive control for the up-front commit: the check pass never
    activates an entry, so nothing else lands the piece first. It can fail
    because Move cuts the source on press, so an uncommitted piece leaves the
    file's 2..5 square empty rather than holding the original pixels."""
    _three(window, sample_png, tmp_path)
    window.activate_document(0)
    _float_a_piece(window)
    assert window.canvas.tool_is_live
    batch.all_images = True

    window.save_batch_as()

    assert png_doc.load(batch.folder / "TROOA1.png").layers[0].pixels[2:5, 2:5].any()


def test_duplicate_names_grey_ok(window, sample_png, tmp_path, batch):
    _three(window, sample_png, tmp_path)
    batch.all_images = True
    batch.pattern = "TROOA1"

    window.save_batch_as()

    assert batch.ok_was_enabled is False
    assert batch.dialogs[0].readout.text() == (
        "3 images would all be TROOA1.png: add {n} or {A}"
    )
    assert list(batch.folder.iterdir()) == []


def test_a_shifted_set_onto_the_next_image_is_blocked(window, sample_png, tmp_path, batch):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    a.write_bytes(sample_png.read_bytes())
    b.write_bytes(sample_png.read_bytes())
    window.load_path(a)
    window.load_path(b)
    batch.folder = tmp_path
    batch.all_images = True
    batch.pattern = "{a}"
    batch.letter = "B"

    window.save_batch_as()

    assert batch.ok_was_enabled is False
    assert batch.dialogs[0].readout.text() == "b.png is open as another image"


@pytest.mark.parametrize("how", ["relative", "symlink"])
def test_a_shift_onto_a_file_opened_through_another_spelling_is_blocked(
    window, sample_png, tmp_path, batch, monkeypatch, how
):
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.png").write_bytes(sample_png.read_bytes())
    (real / "b.png").write_bytes(sample_png.read_bytes())
    window.load_path(real / "a.png")
    if how == "relative":
        monkeypatch.chdir(real)
        window.load_path(Path("b.png"))
    else:
        link = tmp_path / "link"
        os.symlink(real, link)
        window.load_path(link / "b.png")
    batch.folder = real.resolve()
    batch.all_images = True
    batch.pattern = "{a}"
    batch.letter = "B"
    batch.format = ".png"

    window.save_batch_as()

    assert batch.ok_was_enabled is False
    reason = batch.dialogs[0].readout.text()
    assert reason == "b.png is open as another image"


def test_a_group_member_target_greys_ok(window, sample_png, tmp_path, batch):
    window.load_path(sample_png)
    window.document_groups.add("g", [batch.folder / "TROOA1.png"])

    window.save_batch_as()

    assert batch.ok_was_enabled is False
    assert batch.dialogs[0].readout.text() == "TROOA1.png belongs to a document group"


def test_two_copies_of_one_file_the_one_targeting_its_own_path_saves_in_place(
    window, sample_png, tmp_path, batch, boxes
):
    other = tmp_path / "other.png"
    other.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(sample_png)
    window.load_path(other)
    assert len(window._docset) == 3
    _select(window, 0, 2)
    batch.folder = sample_png.parent
    batch.pattern = "{name}"

    window.save_batch_as()

    plan = batch.dialogs[0].plan()
    assert plan.ok
    assert plan.rows[0].in_place
    assert boxes["replace"] == []


def test_an_all_in_place_batch_shows_no_replace_box(
    window, sample_png, tmp_path, batch, boxes
):
    paths = _three(window, sample_png, tmp_path)
    batch.folder = tmp_path
    batch.pattern = "{name}"
    batch.all_images = True

    window.save_batch_as()

    assert boxes["replace"] == []
    assert [entry.path for entry in window._docset] == paths
    assert all(entry.document.history.is_clean for entry in window._docset)


def test_an_existing_target_asks_once_and_cancel_writes_nothing(
    window, sample_png, tmp_path, batch, boxes
):
    _three(window, sample_png, tmp_path)
    (batch.folder / "TROOA1.png").write_bytes(b"old")
    (batch.folder / "TROOB1.png").write_bytes(b"old")
    boxes["answers"]["replace"] = False
    batch.all_images = True

    window.save_batch_as()

    assert boxes["replace"] == [["TROOA1.png", "TROOB1.png"]]
    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.png", "TROOB1.png"]
    assert (batch.folder / "TROOA1.png").read_bytes() == b"old"
    assert not window._docset[0].document.history.is_clean


def test_a_refused_row_is_skipped_and_named(
    window, sample_png, tmp_path, batch, boxes, monkeypatch
):
    _three(window, sample_png, tmp_path)
    real = main_window._save_refusal_message

    def refusal(document, path):
        if path.name == "TROOB1.png":
            return "Cannot save TROOB1.png: no."
        return real(document, path)

    monkeypatch.setattr(main_window, "_save_refusal_message", refusal)
    batch.all_images = True

    window.save_batch_as()

    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.png", "TROOC1.png"]
    assert len(boxes["problems"]) == 1
    assert "TROOB1.png" in boxes["problems"][0]
    assert window.status_message == "Saved 2 of 3 images"


def test_a_write_failure_leaves_the_others_written(
    window, sample_png, tmp_path, batch, boxes, monkeypatch
):
    _three(window, sample_png, tmp_path)
    real = formats.save_any

    def save_any(document, path, **options):
        if Path(path).name == "TROOB1.png":
            raise OSError("disk full")
        return real(document, path, **options)

    monkeypatch.setattr(formats, "save_any", save_any)
    batch.all_images = True

    window.save_batch_as()

    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.png", "TROOC1.png"]
    assert len(boxes["problems"]) == 1 and "disk full" in boxes["problems"][0]
    assert not window._docset[1].document.history.is_clean
    assert window._docset[1].path == tmp_path / "second.png"


def _record_saves(monkeypatch):
    written = []
    real = formats.save_any

    def save_any(document, path, **options):
        written.append((Path(path).name, options))
        return real(document, path, **options)

    monkeypatch.setattr(formats, "save_any", save_any)
    return written


def _two_layered(tmp_path, window):
    for stem in ("one", "two"):
        path = tmp_path / f"{stem}.daub"
        formats.save_any(_indexed_document(layers=2), path)
        window.load_path(path)


def test_two_png_rows_with_the_same_losses_share_one_prompt(window, tmp_path, batch, boxes):
    _two_layered(tmp_path, window)
    batch.all_images = True
    batch.format = ".png"

    window.save_batch_as()

    assert len(boxes["question"]) == 1
    text = boxes["question"][0]
    assert text.startswith("2 images will each be saved as a PNG image.")
    assert "TROOA1.png, TROOB1.png:" in text
    assert text.count("cannot hold a layer stack") == 1


def test_two_jpeg_rows_get_one_quality_dialog_and_no_box(
    window, sample_png, tmp_path, batch, boxes, monkeypatch
):
    _three(window, sample_png, tmp_path)
    _select(window, 0, 1)
    opened = []

    class FakeJpeg:
        def __init__(self, message, quality, parent, title="", **_kwargs):
            opened.append((message, title))

        def exec_(self):
            return QDialog.Accepted

        def quality(self):
            return 55

    monkeypatch.setattr(main_window, "JpegSaveDialog", FakeJpeg)
    written = _record_saves(monkeypatch)
    batch.format = ".jpg"

    window.save_batch_as()

    assert len(opened) == 1 and opened[0][1] == "Save as JPEG"
    assert boxes["question"] == []
    assert sorted(p.name for p in batch.folder.iterdir()) == ["TROOA1.jpg", "TROOB1.jpg"]
    assert [options for _, options in written] == [{"quality": 55}, {"quality": 55}]


def test_the_batch_quality_prompt_opens_on_the_last_quality_saved(
    window, sample_png, tmp_path, batch, boxes, monkeypatch
):
    _three(window, sample_png, tmp_path)
    _select(window, 0, 1)
    offered = []

    class FakeJpeg:
        def __init__(self, message, quality, parent, title="", **_kwargs):
            offered.append(quality)

        def exec_(self):
            return QDialog.Accepted

        def quality(self):
            return 55

    monkeypatch.setattr(main_window, "JpegSaveDialog", FakeJpeg)
    _record_saves(monkeypatch)
    batch.format = ".jpg"

    window.save_batch_as()
    window.save_batch_as()

    assert offered == [jpeg_doc.DEFAULT_QUALITY, 55]


def test_the_batch_webp_prompt_opens_on_the_last_answer(
    window, sample_png, tmp_path, batch, monkeypatch
):
    from daubed.io import webp_doc

    _two_layered(tmp_path, window)
    window.load_path(sample_png)
    offered = []

    class FakeWebp:
        def __init__(self, message_for, quality, parent, **kwargs):
            offered.append((quality, kwargs["lossy_default"]))

        def exec_(self):
            return QDialog.Accepted

        def lossless(self):
            return False

        def quality(self):
            return 40

    monkeypatch.setattr(main_window, "WebpSaveDialog", FakeWebp)
    _record_saves(monkeypatch)
    batch.all_images = True
    batch.format = ".webp"

    window.save_batch_as()
    window.save_batch_as()

    assert offered == [(webp_doc.DEFAULT_QUALITY, False), (40, True)]


def test_a_save_time_warning_is_counted(window, sample_png, tmp_path, batch, monkeypatch):
    _three(window, sample_png, tmp_path)
    real = formats.save_any

    def save_any(document, path, **options):
        result = real(document, path, **options)
        if Path(path).name == "TROOC1.png":
            document.warnings.append("promoted")
        return result

    monkeypatch.setattr(formats, "save_any", save_any)
    batch.all_images = True

    window.save_batch_as()

    assert window.status_message == "Saved 3 images, 1 with a warning"


def test_the_fields_are_remembered_on_ok(persistent_window, settings, sample_png, batch):
    persistent_window.load_path(sample_png)
    batch.pattern = "X{n:3}"

    persistent_window.save_batch_as()

    assert settings.batch_save_fields.pattern == "X{n:3}"
    assert (batch.folder / "X001.png").exists()


def test_the_action_is_enabled_only_with_an_image_open(window, sample_png):
    action = window._actions["file-save-batch"]
    assert action.isEnabled() is False
    window.load_path(sample_png)
    assert action.isEnabled() is True
    window.close_file()
    assert action.isEnabled() is False


def test_the_registry_row_ships_unbound():
    row = command_registry.by_id()["file-save-batch"]
    assert row.label == "Save Batch As..."
    assert row.default == ""


def test_batch_save_fields_round_trip_and_degrade_alone(tmp_path):
    store = WindowSettings(QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    assert store.batch_save_fields == BatchSaveFields()
    fields = BatchSaveFields(pattern="T{A}", number_start=7, letter_start="C", format=".bmp")
    store.batch_save_fields = fields
    assert store.batch_save_fields == fields
    store._settings.setValue("batch_save/number_start", "junk")
    store._settings.setValue("batch_save/format", ".nope")
    assert store.batch_save_fields == BatchSaveFields(pattern="T{A}", letter_start="C")
    store.batch_save_fields = BatchSaveFields()
    assert store._settings.allKeys() == []


def test_a_thirty_image_group_lists_six_names():
    names = [f"TROO{i}.png" for i in range(30)]
    text = batch_losses_message([("PNG image", [("Body.", names)])])
    shown = ", ".join(names[:6])
    assert f"{shown} and 24 more:" in text
    assert "TROO6.png" not in text


def test_the_format_combo_lists_each_writable_format_once(window, sample_png, batch):
    window.load_path(sample_png)
    window.save_batch_as()
    combo = batch.dialogs[0].format_combo
    data = [combo.itemData(i) for i in range(combo.count())]
    assert data == [""] + [exts[0] for _, exts in formats.WRITABLE_FORMATS]


def test_webp_answers_reach_only_the_rows_the_dialog_named(
    window, sample_png, tmp_path, batch, monkeypatch
):
    from daubed.io import webp_doc
    from daubed.save_losses import save_losses_body

    _two_layered(tmp_path, window)
    window.load_path(sample_png)
    opened = []

    class FakeWebp:
        def __init__(self, message_for, quality, parent, **kwargs):
            opened.append((message_for(False), kwargs))

        def exec_(self):
            return QDialog.Accepted

        def lossless(self):
            return False

        def quality(self):
            return 40

    monkeypatch.setattr(main_window, "WebpSaveDialog", FakeWebp)
    written = _record_saves(monkeypatch)
    batch.all_images = True
    batch.format = ".webp"
    targets = ["TROOA1.webp", "TROOB1.webp", "TROOC1.webp"]
    expected = []
    for entry, name in zip(window._docset, targets):
        animate = webp_doc.saves_animated(entry.document)
        body = save_losses_body(entry.document, Path(name), animate)
        expected.append(
            {} if body is None else {"lossless": False, "animated": animate, "quality": 40}
        )
    assert any(expected), "the fixture needs at least one row with losses"

    window.save_batch_as()

    assert len(opened) == 1
    # No animation offer in a batch; only the remembered-answer keywords.
    assert opened[0][1] == {"lossy_default": False, "codec_default": webp_doc.DEFAULT_QUALITY}
    assert [options for _, options in written] == expected


def test_an_untitled_image_falls_back_to_png(window, sample_png, batch):
    window.load_path(sample_png)
    window._adopt_document(_indexed_document(), None, append=True)
    batch.all_images = True
    batch.pattern = "X{n}"

    window.save_batch_as()

    assert sorted(p.name for p in batch.folder.iterdir()) == ["X1.png", "X2.png"]


def test_a_missing_folder_greys_ok(window, sample_png, tmp_path, batch):
    window.load_path(sample_png)
    batch.folder = tmp_path / "nope"

    window.save_batch_as()

    assert batch.ok_was_enabled is False
    assert batch.dialogs[0].readout.text().startswith("There is no folder")


def test_the_fields_are_stored_even_when_a_later_prompt_is_cancelled(
    persistent_window, settings, sample_png, batch, boxes
):
    persistent_window.load_path(sample_png)
    batch.pattern = "Y{n}"
    (batch.folder / "Y1.png").write_bytes(b"old")
    boxes["answers"]["replace"] = False

    persistent_window.save_batch_as()

    assert settings.batch_save_fields.pattern == "Y{n}"
    assert (batch.folder / "Y1.png").read_bytes() == b"old"


# Answering shows the real box, which Qt's offscreen platform cannot do on
# Windows without crashing; `unanswered` returns before showing it.
@pytest.mark.parametrize(
    "answer",
    [
        pytest.param("save", marks=pytest.mark.real_message_box),
        pytest.param("escape", marks=pytest.mark.real_message_box),
        "unanswered",
    ],
)
def test_the_replace_question_only_proceeds_on_save(qapp, monkeypatch, answer):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    seen = {}

    def answering(box):
        seen["text"] = box.text()
        seen["default"] = box.standardButton(box.defaultButton())
        if answer == "unanswered":
            return 0
        box.show()
        if answer == "escape":
            QTest.keyClick(box, Qt.Key_Escape)
        else:
            box.button(QMessageBox.Save).click()
        box.hide()
        return box.result()

    monkeypatch.setattr(QMessageBox, "exec_", answering)

    assert REAL_CONFIRM_REPLACE_MANY(None, ["a.png", "b.png"]) is (answer == "save")
    assert seen["text"] == "2 files already exist. Replace them?"
    assert seen["default"] == QMessageBox.Cancel


def test_the_problems_box_shows_the_text_as_plain_text(qapp, monkeypatch):
    seen = {}

    def shown(box):
        seen["text"] = box.text()
        seen["format"] = box.textFormat()
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec_", shown)
    REAL_SHOW_BATCH_PROBLEMS(None, "<b>x</b>")

    from PyQt5.QtCore import Qt

    assert seen == {"text": "<b>x</b>", "format": Qt.PlainText}
