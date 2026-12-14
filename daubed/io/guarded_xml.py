"""Parsing a small foreign XML file with expat, refusing what could make the
parse cost more than the file.

**Expat directly, not ElementTree.** A text check for `<!DOCTYPE` is
bypassable: a UTF-16 file's bytes do not contain the ASCII spelling, and
ElementTree expands an internal DTD's entities with no hook to stop it. Expat
decodes the declared encoding before it reports a doctype or an entity
declaration, so refusing both in their handlers holds whatever the encoding.
Each caller bounds its read too, at the read itself.

**A DOCTYPE naming only an external DTD can be allowed**, and an SVG reader
does: a plain `<!DOCTYPE svg PUBLIC ...>` heads about one real SVG in a
hundred. Expat never fetches an external DTD, and entities can only be
declared in an internal subset, which stays refused.

Stdlib only and Qt-free, like the rest of `io/`.
"""

from __future__ import annotations

from xml.parsers import expat


class XmlRefused(Exception):
    """The file is not XML this program will parse, or a handler stopped the
    parse by raising this. The message is user-worded."""


def _refuse_entity(*_args) -> None:
    raise XmlRefused("the file declares an entity, which a gradient never needs")


def parse(data: bytes, start, end=None, characters=None, *, external_dtd: bool = False) -> None:
    """Run expat over `data` with the given element and text handlers. Raises
    `XmlRefused` for a DTD (with `external_dtd`, only for one with an internal
    subset), an entity declaration, an encoding Python cannot decode one byte
    at a time, or anything that is not XML."""

    def refuse_doctype(_name, _system, _public, has_internal_subset) -> None:
        if has_internal_subset or not external_dtd:
            raise XmlRefused("the file declares a DTD, which a gradient never needs")

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = refuse_doctype
    parser.EntityDeclHandler = _refuse_entity
    parser.StartElementHandler = start
    if end is not None:
        parser.EndElementHandler = end
    if characters is not None:
        parser.CharacterDataHandler = characters
    try:
        parser.Parse(data, True)
    except (expat.ExpatError, LookupError, ValueError) as exc:
        # An encoding declaration reaches Python's codecs: an unknown name is
        # a LookupError and a multi-byte one a ValueError, neither an ExpatError.
        raise XmlRefused(f"not readable as XML: {exc}") from exc


__all__ = ["XmlRefused", "parse"]
