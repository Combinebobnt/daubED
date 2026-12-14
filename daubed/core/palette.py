"""Indexed-document palette: uint8 RGBA entries, premultiplied LUT, transparent
index.

**Frozen and value-immutable by construction.** Every edit returns a new
Palette via with_entry/with_entries. That is not stylistic: the reference
implementation this replaces cached derived tables and never invalidated them,
so a palette edit left stale colours on screen. An object that cannot change
cannot go stale, and it also hands the eventual undo system palette-edit
support for free: storing the old reference is sufficient, because it cannot
have been mutated behind undo's back.

**Per-index alpha is authoritative; `transparent_index` is a derived
convenience, never the compositing authority.** Alpha comes from tRNS per the
PNG spec: `alpha[i] = trns[i] if i < len(trns) else 255`. Real sprite sets
hold files with *two* fully-transparent indices, so a scalar "the
transparent index" cannot describe them: compositing consults `opaque_lut`,
and a `!= transparent_index` test would render the second one as an opaque
black hole. Others carry a real partial-alpha ramp rather than a single
value.

Palette length is never normalised to 256: real files often have a shorter
PLTE (a handful of entries, sometimes) and rewriting those is exactly the
helpful-rewrite class this project exists to prevent. `trns_length` preserves
the tRNS payload's original length for the same reason: deriving it by
trimming trailing 255s would rewrite the common 256-byte tRNS (one zero, the
rest opaque) down to 1 byte. The
display LUTs are padded to a full 256 entries regardless, so an out-of-range
index disappears rather than raising or rendering black.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LUT_SIZE = 256

#: Unique colours `nearest_indices` measures at once: about 50 MB of distances
#: against a full palette, whatever the image's colour count.
NEAREST_BLOCK_ROWS = 16384


def _premultiply(entries: np.ndarray) -> np.ndarray:
    """Pack (N,4) straight RGBA into ARGB32-premultiplied uint32, the layout a
    Qt Format_ARGB32_Premultiplied image expects. Rounds to nearest rather
    than truncating, so a 50%-alpha mid-grey doesn't drift darker every time
    it's expanded."""
    rgba = entries.astype(np.uint32)
    a = rgba[:, 3]
    r = (rgba[:, 0] * a + 127) // 255
    g = (rgba[:, 1] * a + 127) // 255
    b = (rgba[:, 2] * a + 127) // 255
    return ((a << 24) | (r << 16) | (g << 8) | b).astype(np.uint32)


def _freeze(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True, eq=False)
class Palette:
    """An indexed document's colour table.

    eq=False is mandatory, not a preference: a dataclass-generated __eq__ over
    an ndarray field returns an array, and the first `palette_a == palette_b`
    would raise "truth value of an array is ambiguous". Explicit __eq__ and
    __hash__ are defined below instead.
    """

    entries: np.ndarray  # (N,4) uint8 straight RGBA, N == the original PLTE length
    trns_length: int | None = None  # original tRNS payload length, None if absent

    # Derived, computed once in __post_init__ and never recomputed. All three
    # are padded to LUT_SIZE entries regardless of N.
    lut_straight: np.ndarray = field(init=False, repr=False, compare=False)
    lut_premul: np.ndarray = field(init=False, repr=False, compare=False)
    opaque_lut: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        entries = np.ascontiguousarray(self.entries, dtype=np.uint8)
        if entries.ndim != 2 or entries.shape[1] != 4:
            raise ValueError(f"palette entries must be (N,4), got {entries.shape}")
        n = entries.shape[0]
        if not 1 <= n <= LUT_SIZE:
            raise ValueError(f"palette must have 1..{LUT_SIZE} entries, got {n}")
        if self.trns_length is not None:
            if not 0 <= self.trns_length <= n:
                raise ValueError(
                    f"trns_length {self.trns_length} outside 0..{n}; a tRNS chunk "
                    "longer than its PLTE is not valid PNG"
                )

        lut_straight = np.zeros((LUT_SIZE, 4), dtype=np.uint8)
        lut_straight[:n] = entries
        lut_premul = np.zeros(LUT_SIZE, dtype=np.uint32)
        lut_premul[:n] = _premultiply(entries)
        opaque_lut = np.zeros(LUT_SIZE, dtype=bool)
        opaque_lut[:n] = entries[:, 3] != 0

        # A frozen dataclass blocks plain attribute assignment; object.__setattr__
        # is the sanctioned way to populate derived fields here. Setting
        # flags.writeable = False afterwards does *not* substitute for it.
        object.__setattr__(self, "entries", _freeze(entries))
        object.__setattr__(self, "lut_straight", _freeze(lut_straight))
        object.__setattr__(self, "lut_premul", _freeze(lut_premul))
        object.__setattr__(self, "opaque_lut", _freeze(opaque_lut))

    def __len__(self) -> int:
        return int(self.entries.shape[0])

    @property
    def nbytes(self) -> int:
        """What a history item holding this costs the stack's budget.

        Small (about a kilobyte), so it was never a live defect that the
        parametric tier reported palette edits as free. It is answered anyway
        because that tier now asks its values rather than assuming they are
        scalars, and a value that declines to answer is the shape of the bug
        the asking was introduced to prevent.
        """
        return int(self.entries.nbytes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Palette):
            return NotImplemented
        return self.trns_length == other.trns_length and np.array_equal(
            self.entries, other.entries
        )

    def __hash__(self) -> int:
        return hash((self.entries.tobytes(), self.trns_length))

    def __repr__(self) -> str:
        return f"Palette(entries={len(self)}, trns_length={self.trns_length})"

    # ------------------------------------------------------------------
    # Construction and serialisation
    # ------------------------------------------------------------------

    @classmethod
    def from_rgb_bytes(cls, rgb: bytes, trns: bytes | None = None) -> Palette:
        """Build from packed RGB triples plus an optional packed alpha table.

        Deliberately format-neutral ("packed RGB triples"), not PNG-specific:
        the same layout is what PLAYPAL, ACT and GPL palette interchange use,
        so this one constructor serves those too when they arrive. PNG's own
        tRNS semantics stay in io/png_doc.py.
        """
        if len(rgb) % 3 != 0:
            raise ValueError(f"packed RGB data must be a multiple of 3, got {len(rgb)}")
        n = len(rgb) // 3
        if n == 0:
            raise ValueError("packed RGB data is empty")

        entries = np.zeros((n, 4), dtype=np.uint8)
        entries[:, :3] = np.frombuffer(rgb, dtype=np.uint8).reshape(n, 3)
        entries[:, 3] = 255

        trns_length = None
        if trns is not None:
            if len(trns) > n:
                raise ValueError(
                    f"alpha table has {len(trns)} entries but the palette has {n}; "
                    "a tRNS chunk longer than its PLTE is not valid PNG"
                )
            entries[: len(trns), 3] = np.frombuffer(trns, dtype=np.uint8)
            trns_length = len(trns)

        return cls(entries=entries, trns_length=trns_length)

    def to_rgb_bytes(self) -> bytes:
        """Packed RGB triples, at the palette's own length, never padded to 256."""
        return np.ascontiguousarray(self.entries[:, :3]).tobytes()

    def to_alpha_bytes(self) -> bytes | None:
        """Packed alpha table at the *original* tRNS length, or None if this
        palette never had one. Length is preserved rather than derived; see
        the module docstring."""
        if self.trns_length is None:
            return None
        return np.ascontiguousarray(self.entries[: self.trns_length, 3]).tobytes()

    # ------------------------------------------------------------------
    # Transparency
    # ------------------------------------------------------------------

    @property
    def alphas(self) -> np.ndarray:
        """(N,) uint8 view of the per-index alpha channel."""
        return self.entries[:, 3]

    @property
    def transparent_indices(self) -> tuple[int, ...]:
        """Every index with alpha == 0, ascending. Partial alpha is *not*
        included: see `opaque_lut` for why."""
        return tuple(int(i) for i in np.flatnonzero(self.entries[:, 3] == 0))

    @property
    def transparent_index(self) -> int | None:
        """The lowest fully-transparent index, or None.

        A convenience for the UI label and for what the pencil/eraser writes.
        **Not** what compositing consults. Use `opaque_lut`, which is
        correct for files carrying two transparent indices.
        """
        found = self.transparent_indices
        return found[0] if found else None

    @property
    def has_partial_alpha(self) -> bool:
        alphas = self.entries[:, 3]
        return bool(np.any((alphas != 0) & (alphas != 255)))

    # ------------------------------------------------------------------
    # Edits (each returns a new Palette)
    # ------------------------------------------------------------------

    def with_entry(self, index: int, rgba) -> Palette:
        """Copy with one entry replaced. `rgba` is a 4-sequence of 0..255."""
        return self.with_entries({index: rgba})

    def with_entries(self, changes: dict[int, object]) -> Palette:
        """Copy with several entries replaced at once.

        Extends `trns_length` when needed. Without that, setting alpha at an
        index past the original tRNS length would vanish silently at save:
        the data is in memory, the file just never carries it.
        """
        n = len(self)
        entries = np.array(self.entries, dtype=np.uint8, copy=True)
        for index, rgba in changes.items():
            if not 0 <= index < n:
                raise IndexError(f"palette index {index} outside 0..{n - 1}")
            value = np.asarray(rgba, dtype=np.uint8)
            if value.shape != (4,):
                raise ValueError(f"entry must be 4 values (RGBA), got {value.shape}")
            entries[index] = value

        non_opaque = np.flatnonzero(entries[:, 3] != 255)
        if non_opaque.size == 0:
            trns_length = None
        else:
            needed = int(non_opaque[-1]) + 1
            trns_length = max(self.trns_length or 0, needed)

        return Palette(entries=entries, trns_length=trns_length)

    def with_rgb_from(self, source: Palette) -> Palette:
        """Copy with RGB taken from `source`, alpha kept entirely as `self`'s
        own, index for index.

        Built for attaching a real palette to a Doom lump's placeholder ramp:
        `self` is the ramp, already carrying whatever transparency the lump's
        own structure implies, and `source` is a palette the user picked that
        knows nothing about that structure. RGB comes from `source` for
        indices `0..min(len(source), len(self))-1`; indices beyond that keep
        `self`'s own RGB rather than raising, since a too-short source
        palette is a deliberate simplification here, not a refusal case.
        """
        n = len(self)
        entries = np.array(self.entries, dtype=np.uint8, copy=True)
        take = min(len(source), n)
        entries[:take, :3] = source.entries[:take, :3]
        return Palette(entries=entries, trns_length=self.trns_length)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def indices_of(self, rgba) -> tuple[int, ...]:
        """Every index matching all four channels exactly, ascending."""
        value = np.asarray(rgba, dtype=np.uint8)
        if value.shape != (4,):
            raise ValueError(f"colour must be 4 values (RGBA), got {value.shape}")
        matches = np.flatnonzero((self.entries == value).all(axis=1))
        return tuple(int(i) for i in matches)

    def index_of(self, rgba) -> int | None:
        """The lowest index matching all four channels exactly, or None.

        Matching on alpha as well as RGB is the point, not an accident: real
        Doom palettes hold byte-identical duplicate entries (doom.wad's has
        249 unique colours in 256), and the transparent index (usually 247, which
        repeats the black at index 0) can duplicate an opaque colour. Matching on RGB
        alone could hand back the transparent index for an opaque colour and
        punch a hole in the image.
        """
        found = self.indices_of(rgba)
        return found[0] if found else None

    def eligible_indices(
        self, *, exclude=None, exclude_transparent: bool = True
    ) -> np.ndarray:
        """The indices a nearest-colour search may land on, ascending.

        `nearest_indices`' own candidate rule, public so another search over
        the same palette (error diffusion) cannot disagree with it about which
        entries a colour may reach: alpha-0 entries drop out unless
        `exclude_transparent` is False, and so does every index in `exclude`.
        Raises `ValueError` when nothing is left.
        """
        candidates = np.arange(len(self))
        if exclude_transparent:
            candidates = candidates[self.entries[candidates, 3] != 0]
        if exclude:
            excluded = frozenset(int(i) for i in exclude)
            candidates = np.array(
                [index for index in candidates.tolist() if index not in excluded],
                dtype=candidates.dtype,
            )
        if candidates.size == 0:
            raise ValueError(
                "no palette entry is eligible for quantisation: every index "
                "was excluded or transparent"
            )
        return candidates

    def nearest_indices(
        self, rgb, *, exclude=None, exclude_transparent: bool = True
    ) -> np.ndarray:
        """Quantise RGB colours to their nearest palette indices, by squared
        Euclidean distance in RGB.

        `rgb` is an array whose last axis is 3 (any leading shape); the
        result is the same leading shape, `uint8`. **Reduced to unique
        colours before the distance matrix is built** (sprites have very few
        uniques), then a `(U, C)` matrix over those and the eligible
        candidates alone, built `NEAREST_BLOCK_ROWS` rows at a time. A naive
        `(P, 256)` float64 matrix costs 2 KB a pixel, about 1 GB at
        700x700, so per-pixel is not an option; `U` is bounded by
        how many colours the *source* actually uses, not by its pixel count.
        A 2048x2048 photo with 3.4 million distinct colours is the case the
        blocks and the single matrix product are for: about 22 s with the
        whole `(U, C, 3)` difference array built, a few seconds without.

        `exclude_transparent=True` (the default) drops every alpha-0 index
        from candidacy: an opaque source colour must never quantise onto a
        hole by proximity alone, which is the exact `index_of` reasoning one
        level up applied to a nearest search that has no exact-match
        alternative to fall back on. `exclude` names further indices to
        drop by the same mechanism: a Doom palette's duplicate-colour
        entries (index 247 and its duplicates, in doom.wad's base palette) that
        a caller wants unreachable regardless of alpha.
        """
        values = np.asarray(rgb)
        if values.shape[-1] != 3:
            raise ValueError(
                f"colours must end in 3 channels (RGB), got shape {values.shape}"
            )
        original_shape = values.shape[:-1]
        flat = values.reshape(-1, 3).astype(np.int32)

        candidates = self.eligible_indices(
            exclude=exclude, exclude_transparent=exclude_transparent
        )

        palette_rgb = self.entries[candidates, :3].astype(np.int64)
        if flat.size and flat.min() >= 0 and flat.max() <= 255:
            # Packed to one integer per colour: a 1-D unique is several times
            # faster than `axis=0`'s row sort, and the order does not matter.
            packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
            keys, inverse = np.unique(packed, return_inverse=True)
            unique = np.stack([keys >> 16, (keys >> 8) & 0xFF, keys & 0xFF], axis=1)
        else:
            unique, inverse = np.unique(flat, axis=0, return_inverse=True)
        # `|P|^2 - 2 c.P` as one product, `[c, 1] @ [-2P, |P|^2]`: it differs
        # from the squared distance by `|c|^2` per row, so the minimum is the
        # same, and every term is an integer float64 holds exactly, so ties
        # still go to the first candidate. In blocks of unique rows, since a
        # truecolour photo reaches millions of uniques.
        weighted = np.empty((4, len(palette_rgb)), dtype=np.float64)
        weighted[:3] = -2 * palette_rgb.T
        weighted[3] = (palette_rgb**2).sum(axis=1)
        nearest_candidate = np.empty(len(unique), dtype=np.intp)
        for start in range(0, len(unique), NEAREST_BLOCK_ROWS):
            block = unique[start : start + NEAREST_BLOCK_ROWS]
            lifted = np.ones((len(block), 4), dtype=np.float64)
            lifted[:, :3] = block
            nearest_candidate[start : start + len(block)] = np.argmin(lifted @ weighted, axis=1)
        unique_result = candidates[nearest_candidate]

        return unique_result[inverse.reshape(-1)].astype(np.uint8).reshape(original_shape)
