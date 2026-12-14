"""Named groups of documents, by path. Qt-free, like `document_set.py`.

**A group is an ordered list of paths, not a list of open entries.** A group
has to survive its members being closed, since that is the whole feature, and
`OpenDocument.uid` dies with the entry: object identity cannot be what a group
holds onto. Membership of an *open* document is therefore derived rather than
stored: an entry belongs to a group iff its resolved path is in that group's
list. Closing one member with the strip's close-x leaves the group's own list
untouched, so reopening the group brings that file back.

**Nothing here is undoable, and it cannot be**, the same argument
`document_set.py` makes for itself: opening or grouping a file records
nothing on any document's own history stack, and there is no history tier
above the document for an act like this to belong to.

**Paths are resolved on the way in**, matching `WindowSettings.note_recent`:
two spellings of the same file must not silently create two memberships.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DocumentGroup:
    """One named group: an ordered list of member paths, and a view flag.

    `collapsed` is a pure view flag, not a fact about which members are open:
    a group can be collapsed while every member is closed, or expanded while
    every member is open. Kept here rather than derived so toggling it does
    not require touching any open document at all.
    """

    name: str
    paths: list[Path] = field(default_factory=list)
    collapsed: bool = False


class DocumentGroups:
    """Every named group, order-preserving and name-unique."""

    def __init__(self) -> None:
        self._groups: list[DocumentGroup] = []

    # -- queries ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._groups)

    def __iter__(self):
        return iter(self._groups)

    def __getitem__(self, name: str) -> DocumentGroup | None:
        for group in self._groups:
            if group.name == name:
                return group
        return None

    def names(self) -> list[str]:
        return [group.name for group in self._groups]

    def group_for_path(self, path: Path) -> DocumentGroup | None:
        """The group `path` belongs to, or None.

        `path` is resolved here so a caller can hand over whatever an
        `OpenDocument.path` happens to be spelled as; every stored path was
        already resolved on the way in, so this is the one place the two
        forms are made to agree.
        """
        resolved = Path(path).resolve()
        for group in self._groups:
            if resolved in group.paths:
                return group
        return None

    # -- mutators -------------------------------------------------------------

    def add(self, name: str, paths=()) -> DocumentGroup:
        """Create a new group. Raises `ValueError` on a name clash.

        A clash is refused rather than silently merged or renamed: two
        groups the user meant to keep apart colliding into one because they
        happened to share a name would be a worse surprise than an error at
        the moment it is typed.
        """
        if self[name] is not None:
            raise ValueError(f"a group named {name!r} already exists")
        group = DocumentGroup(name=name, paths=[Path(p).resolve() for p in paths])
        self._groups.append(group)
        return group

    def remove(self, name: str) -> None:
        """Delete the grouping, never a file. A no-op if `name` is unknown."""
        self._groups = [group for group in self._groups if group.name != name]

    def rename(self, old: str, new: str) -> None:
        """Rename a group in place, keeping its position. Raises on a clash."""
        if old == new:
            return
        group = self[old]
        if group is None:
            raise KeyError(old)
        if self[new] is not None:
            raise ValueError(f"a group named {new!r} already exists")
        group.name = new

    def assign(self, name: str, path: Path) -> None:
        """Put `path` in group `name`, removing it from any other group first.

        **This is what enforces "a document is in at most one group"**, in
        the model rather than at each call site: every caller that wants a
        document moved between groups can call this once rather than
        remembering to unassign first.
        """
        group = self[name]
        if group is None:
            raise KeyError(name)
        resolved = Path(path).resolve()
        self.unassign(resolved)
        group.paths.append(resolved)

    def unassign(self, path: Path) -> None:
        """Remove `path` from whichever group holds it, if any."""
        resolved = Path(path).resolve()
        for group in self._groups:
            if resolved in group.paths:
                group.paths.remove(resolved)

    def replace_path(self, old: Path, new: Path) -> None:
        """Rewrite `old` to `new` in whichever group holds it, if any.

        For Save As on a grouped document: membership is by path, so saving
        under a new name would otherwise silently drop the document out of
        its group with nothing to explain it. A no-op if `old` is not in any
        group, which is the common case (an ungrouped document being saved
        elsewhere).
        """
        old_resolved = Path(old).resolve()
        new_resolved = Path(new).resolve()
        for group in self._groups:
            if old_resolved in group.paths:
                index = group.paths.index(old_resolved)
                group.paths[index] = new_resolved
                return

    def set_collapsed(self, name: str, flag: bool) -> None:
        group = self[name]
        if group is None:
            raise KeyError(name)
        group.collapsed = bool(flag)

    # -- persistence seam -----------------------------------------------------

    def to_json_ready(self) -> list[dict]:
        """Plain dicts and strings, for `WindowSettings` to serialise.

        Paths as strings: `json.dumps` cannot encode a `Path` object, and the
        settings layer has no business knowing this module's own types.
        """
        return [
            {
                "name": group.name,
                "paths": [str(p) for p in group.paths],
                "collapsed": group.collapsed,
            }
            for group in self._groups
        ]

    @classmethod
    def from_json_ready(cls, data) -> DocumentGroups:
        """The inverse of `to_json_ready`.

        Assumes `data` is already the shape `WindowSettings.document_groups`
        promises: a list of dicts with `name` (str), `paths` (list of str)
        and `collapsed` (bool). Malformed input is that property's job to
        discard, not this constructor's: this classmethod trusts its input,
        the same division `OpenDocument` and `DocumentSet` keep between a
        model and whatever validates what reaches it.
        """
        groups = cls()
        for entry in data:
            groups._groups.append(
                DocumentGroup(
                    name=entry["name"],
                    paths=[Path(p) for p in entry["paths"]],
                    collapsed=bool(entry["collapsed"]),
                )
            )
        return groups
