"""A name-to-entry container with a builtin tier that can be sealed.

**One container, not one base class.** What several kinds of extensible thing
in this program have in common is narrow: map a stable name to the thing that
answers to it, keep the order they were declared in, refuse a name that is
already taken, and be able to undo a batch of registrations that turned out to
be half of a failed load. What they do *not* have in common is a protocol. A
canvas tool is stateful and event-driven; anything that merely transforms a
document is neither, and folding the two into one abstract base would put
`on_press` and `is_live` in the namespace of something that has no pointer.
So the shared piece is this, and the entries stay unrelated to each other.

**The builtin tier is what lets completeness checks stay exact equalities.**
Entries registered before `seal_builtins()` are the ones this program ships and
its test suite covers; anything registered after is not covered and must not be
able to displace one. `register` refuses a name already taken, so a later entry
can never quietly become the answer to a name some other module hardcodes.

**`names()` yields builtins in declaration order first, then later
registrations in the order they arrived, and that is a guarantee rather than an
accident of dict ordering.** Consumers turn it into an order-sensitive tuple
and compare that tuple for equality, so the ordering is load-bearing: a
container that grouped or sorted differently would reorder the Tools panel with
no other symptom. It is stated here because the obvious implementation, a
single insertion-ordered walk, satisfies it by luck and would keep passing if
the guarantee were dropped. The implementation below composes the two tiers
explicitly so that the guarantee is structural.

Qt-free, like the rest of `core/`, and enforced by the headless-import guard.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping


class ShadowedNameError(ValueError):
    """A registration asked for a name that is already answered.

    Refused rather than allowed to win, because several call sites name an
    entry as a literal string: an entry that displaced one of those would break
    the feature reading it with no error raised anywhere and nothing in the
    program able to notice.
    """


class Registry:
    """Names to entries, in registration order, with a sealable builtin tier.

    An entry is anything carrying a `name` attribute, which is the key it is
    filed under. Nothing else about it is inspected, so a class, an instance
    and a dataclass all work.
    """

    def __init__(self, kind: str = "entry") -> None:
        """`kind` is the noun this registry's messages use, such as "tool"."""
        self._kind = kind
        self._entries: dict[str, Any] = {}
        self._builtin_names: list[str] = []
        self._addon_names: list[str] = []
        self._added_at: dict[str, int] = {}
        self._sealed = False
        self._generation = 0

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, entry: Any) -> None:
        """File `entry` under its own `name`, and bump the generation.

        Raises `ShadowedNameError` if the name is taken, naming both the entry
        already holding it and the one asking. That is the same refusal
        whether the incumbent is a builtin or an earlier late registration:
        two things answering to one name is the failure either way.
        """
        name = getattr(entry, "name", None)
        if not isinstance(name, str) or not name:
            raise ValueError(f"a {self._kind} must carry a non-empty name: {entry!r}")
        existing = self._entries.get(name)
        if existing is not None:
            tier = "builtin" if self.is_builtin(name) else "registered"
            raise ShadowedNameError(
                f"{self._kind} name {name!r} is already {tier} to {existing!r}, "
                f"so {entry!r} may not take it"
            )
        self._generation += 1
        self._entries[name] = entry
        self._added_at[name] = self._generation
        if self._sealed:
            self._addon_names.append(name)
        else:
            self._builtin_names.append(name)

    def seal_builtins(self) -> None:
        """Close the builtin tier: everything registered from now on is not.

        Idempotent, so a second call changes nothing. Deliberately not a
        refusal to register afterwards: the point of the seal is to record
        *which* tier an entry landed in, not to freeze the container.
        """
        self._sealed = True

    @property
    def sealed(self) -> bool:
        return self._sealed

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def get(self, name: str) -> Any | None:
        """The entry filed under `name`, or None. Never raises on a miss."""
        return self._entries.get(name)

    def names(self) -> tuple[str, ...]:
        """Builtins in declaration order, then the rest in registration order.

        Composed from the two tiers rather than read off one insertion-ordered
        dict, so the ordering the module docstring promises cannot quietly
        stop being true.
        """
        return tuple(self._builtin_names) + tuple(self._addon_names)

    def builtin_names(self) -> tuple[str, ...]:
        """The names registered before the seal, in declaration order."""
        return tuple(self._builtin_names)

    def addon_names(self) -> tuple[str, ...]:
        """The names registered after the seal, in registration order."""
        return tuple(self._addon_names)

    def is_builtin(self, name: str) -> bool:
        return name in self._builtin_names

    def entries(self) -> Mapping[str, Any]:
        """A read-only, *live* view of name to entry, in `names()` order.

        Live rather than a copy so a consumer holding the view keeps seeing
        the truth after a later registration. Read-only because a caller that
        could write through it would be registering without the name check,
        which is the one thing this container exists to do.
        """
        return MappingProxyType(self._entries)

    # ------------------------------------------------------------------
    # Generations
    # ------------------------------------------------------------------

    @property
    def generation(self) -> int:
        """A counter bumped by every `register`, `rollback_to` and reset.

        Monotonic and never reused, so a value read once stays a usable
        description of "the registry as it was then", and a cache holding one
        can tell it is stale by comparing rather than by being told.
        """
        return self._generation

    def rollback_to(self, generation: int) -> None:
        """Drop everything registered after `generation`, and bump.

        For a load that registered some of its entries and then raised:
        without this, a half-live entry stays in the container, which is worse
        than either finishing or failing outright.

        **Never drops a builtin**, whatever generation is passed. The builtin
        tier is what the program ships, and a caller asking to unwind past it
        is describing a bug rather than an intent worth honouring.
        """
        dropped = [
            name for name in self._addon_names if self._added_at[name] > generation
        ]
        for name in dropped:
            self._addon_names.remove(name)
            del self._entries[name]
            del self._added_at[name]
        self._generation += 1

    def reset_addons(self) -> None:
        """Drop every non-builtin entry, and bump. For test teardown.

        A leaked stub outlives the test that registered it and surfaces in an
        unrelated module, which under a randomised test order is a failure
        nobody can reproduce from the report.
        """
        for name in self._addon_names:
            del self._entries[name]
            del self._added_at[name]
        self._addon_names.clear()
        self._generation += 1


__all__ = ["Registry", "ShadowedNameError"]
