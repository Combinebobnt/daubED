"""Which files a drag offers that this program will actually open.

Synthesized `QMimeData` rather than real drags: `droppable_paths` is a pure
function over a mime payload, so it needs no window and no `QDropEvent`. The
one thing that shape cannot check (that the handlers are reachable at all)
is covered by the wiring test in `test_canvas_widget.py`.
"""

from pathlib import Path

from PyQt5.QtCore import QMimeData, QUrl
from PyQt5.QtGui import QColor, QImage

from daubed.io import formats
from daubed.ui.drops import droppable_paths, dropped_image


def mime_for(*urls) -> QMimeData:
    mime = QMimeData()
    mime.setUrls([QUrl(u) for u in urls])
    return mime


#: An extension deliberately outside the backlog of formats this program might
#: grow. Named once and asserted, since adding a codec for a hardcoded example
#: turns an unrelated refusal test red instead of failing where the list is.
UNCLAIMED_EXTENSION = ".xcf"


def test_the_unclaimed_extension_these_tests_use_is_still_unclaimed():
    assert UNCLAIMED_EXTENSION not in formats.CODECS


def test_a_local_png_is_droppable():
    assert droppable_paths(mime_for("file:///home/user/sprite.png")) == [
        Path("/home/user/sprite.png")
    ]


def test_the_native_format_is_droppable():
    assert droppable_paths(mime_for("file:///home/user/stack.daub")) == [
        Path("/home/user/stack.daub")
    ]


def test_a_gif_path_is_droppable():
    """Cheap, direct insurance that the GIF codec's extension actually
    reached the drop seam, beyond the generic loop below noticing it."""
    assert droppable_paths(mime_for("file:///home/user/clip.gif")) == [
        Path("/home/user/clip.gif")
    ]


def test_a_jpg_path_is_droppable():
    """Cheap, direct insurance that the JPEG codec's extension actually
    reached the drop seam, beyond the generic loop below noticing it. JPEG is
    the first format with two extensions, so this pins `.jpg` specifically:
    the generic loop already covers `.jpeg` since it walks `CODECS` itself."""
    assert droppable_paths(mime_for("file:///home/user/photo.jpg")) == [
        Path("/home/user/photo.jpg")
    ]


def test_every_registered_format_is_droppable():
    """The drop filter reads `CODECS` rather than a list of its own, so a new
    format becomes droppable by being registered. Pinned because this is the
    one seam a new format touches that no other test would notice: a drop
    handler with its own extension list does nothing at all for a format it
    has not been told about, silently, with the OS just drawing a no-drop
    cursor."""
    for extension in formats.CODECS:
        assert droppable_paths(mime_for(f"file:///home/user/sprite{extension}")) == [
            Path(f"/home/user/sprite{extension}")
        ]


def test_an_extension_no_codec_claims_is_refused():
    """Stricter than the Open dialog, whose filter ends in "All files (*)".
    A drag is a gesture, so the OS should draw a no-drop cursor rather than
    the gesture producing an error modal after the fact."""
    assert droppable_paths(mime_for(f"file:///home/user/photo{UNCLAIMED_EXTENSION}")) == []


def test_an_extensionless_file_is_refused():
    assert droppable_paths(mime_for("file:///home/user/README")) == []


def test_a_remote_url_is_refused():
    """A browser drag offers an http URL with no local file behind it.
    `toLocalFile()` returns empty for one, which would become `Path('.')`."""
    assert droppable_paths(mime_for("http://example.com/sprite.png")) == []


def test_a_drag_carrying_no_urls_is_refused():
    """Dragging out of a Windows zip folder offers a file *descriptor* rather
    than a path, and text drags carry no urls at all. Both must refuse
    cleanly rather than raise."""
    mime = QMimeData()
    mime.setText("just some text")
    assert droppable_paths(mime) == []
    assert droppable_paths(QMimeData()) == []


def test_a_mixed_drag_keeps_only_the_supported_files_in_order():
    paths = droppable_paths(
        mime_for(
            f"file:///home/user/photo{UNCLAIMED_EXTENSION}",
            "file:///home/user/second.png",
            "http://example.com/x.png",
            "file:///home/user/first.daub",
        )
    )
    assert paths == [Path("/home/user/second.png"), Path("/home/user/first.daub")]


def test_a_percent_encoded_name_round_trips_to_a_real_path():
    """`toLocalFile()` does the decoding, so nothing may strip the `file://`
    prefix by hand: a name with a space would survive as `%20` and then fail
    to open."""
    assert droppable_paths(mime_for("file:///home/user/my%20sprite.png")) == [
        Path("/home/user/my sprite.png")
    ]


def test_an_uppercase_extension_is_droppable():
    """Windows and macOS both hand over names as typed, and `.PNG` is the same
    file `.png` is."""
    assert droppable_paths(mime_for("file:///home/user/SPRITE.PNG")) == [
        Path("/home/user/SPRITE.PNG")
    ]


def test_a_real_file_with_a_space_survives_the_whole_path(tmp_path):
    """End to end against the filesystem rather than a string compare: the
    decoded path has to be one that actually exists."""
    real = tmp_path / "my sprite.png"
    real.write_bytes(b"")
    (dropped,) = droppable_paths(mime_for(QUrl.fromLocalFile(str(real)).toString()))
    assert dropped == real
    assert dropped.exists()


def test_a_dropped_image_payload_is_read_back(qapp):
    image = QImage(4, 3, QImage.Format_RGBA8888)
    image.fill(QColor(10, 20, 30, 255))
    mime = QMimeData()
    mime.setImageData(image)

    result = dropped_image(mime)

    assert result is not None
    assert not result.isNull()
    assert result.width() == 4
    assert result.height() == 3


def test_a_drag_with_no_image_payload_is_refused(qapp):
    assert dropped_image(mime_for("file:///home/user/sprite.png")) is None
    assert dropped_image(QMimeData()) is None


def test_a_pixmap_payload_is_normalised_to_an_image(qapp):
    """`imageData()` can hand back a `QPixmap` as easily as a `QImage`
    depending on what put it there; the constructor round trip in
    `dropped_image` is what makes both arrive the same way."""
    from PyQt5.QtGui import QPixmap

    pixmap = QPixmap(5, 2)
    pixmap.fill(QColor(1, 2, 3, 255))
    mime = QMimeData()
    mime.setImageData(pixmap)

    result = dropped_image(mime)

    assert result is not None
    assert result.width() == 5
    assert result.height() == 2
