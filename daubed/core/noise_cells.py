"""Radius-limited grain from the CC0-1.0 Paint.NET plugin `Advanced Noise.cs`.

The nearest *claim* wins, not the nearest site: normalising by each site's
radius lets larger claims take more space. Every radius is at most the lattice
spacing, so a site two lattice cells away on either axis is too far away to
claim. The 3x3 scan is exhaustive, including for Stretched, where both the
geometry and the claim distance are evaluated in area-preserving cell space.

The tile cache is keyed by absolute lattice indices, not table offsets. Only
the lattice columns and rows touched by the samples and their one-site ring
are cached. A minified preview can skip arbitrarily many cells without making
its cache grow with the coordinate span rather than the number of samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from daubed.core.noise import gauss_grid, hash32_grid, uniform

DEFAULT_CELL_MODE = "off"
DEFAULT_CELL_AMOUNT = 100
DEFAULT_CELL_MIN = 6
DEFAULT_CELL_MAX = 12
DEFAULT_CELL_VARIATION = 50
DEFAULT_CELL_SOFTNESS = 30
DEFAULT_CELL_STRETCH = 100
CELL_SIZE_RANGE = (2, 64)
CELL_PERCENT_RANGE = (0, 100)
CELL_STRETCH_RANGE = (10, 400)

# Plugin-local streams. The numeric overlap with other effects is intentional.
_ST_JITTER = 0x200
_ST_RADIUS = 0x300
_ST_SITE = 0x400
_UNCLAIMED = 1e30
_RING = np.arange(-1, 2, dtype=np.int64)


def _site_axis(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute site indices, and their cache locations for each of the three offsets."""
    neighbours = indices + _RING[:, None]
    sites, positions = np.unique(neighbours.ravel(), return_inverse=True)
    return sites, positions.reshape(neighbours.shape)


@dataclass(frozen=True)
class _Claims:
    cols: np.ndarray
    rows: np.ndarray
    winner: np.ndarray
    best: np.ndarray
    second: np.ndarray


@dataclass(frozen=True)
class CellNoise:
    """Fixed cell geometry and mixing parameters; no cached state across tiles."""

    blocks: bool
    amount: float
    spacing: float
    min_radius: float
    variation: float
    softness: float
    sx: float
    sy: float

    @classmethod
    def from_values(cls, values) -> CellNoise | None:
        """Resolve Add Noise's options; Off and zero amount need no cell work."""
        mode = values.get("cell_mode", DEFAULT_CELL_MODE)
        amount = int(values.get("cell_amount", DEFAULT_CELL_AMOUNT))
        if mode == "off" or amount == 0:
            return None

        size_min = int(values.get("cell_min", DEFAULT_CELL_MIN))
        size_max = int(values.get("cell_max", DEFAULT_CELL_MAX))
        lo, hi = sorted((size_min, size_max))
        size_lo, size_hi = CELL_SIZE_RANGE
        lo, hi = min(size_hi, max(size_lo, lo)), min(size_hi, max(size_lo, hi))
        stretch = int(values.get("cell_stretch", DEFAULT_CELL_STRETCH))
        sx = math.sqrt(stretch / 100.0) if mode == "stretched" else 1.0
        return cls(
            blocks=mode == "blocks",
            amount=amount / 100.0,
            spacing=hi / 2.0,
            min_radius=lo / 2.0,
            variation=int(values.get("cell_variation", DEFAULT_CELL_VARIATION)) / 100.0,
            softness=int(values.get("cell_softness", DEFAULT_CELL_SOFTNESS)) / 100.0,
            sx=sx,
            sy=1.0 / sx,
        )

    def _claims(self, xs: np.ndarray, ys: np.ndarray, seed: int) -> _Claims:
        cx = (xs + 0.5) / self.sx
        cy = (ys + 0.5) / self.sy
        cols, ix = _site_axis(np.floor(cx / self.spacing).astype(np.int64))
        rows, iy = _site_axis(np.floor(cy / self.spacing).astype(np.int64))
        i, j = cols[None, :], rows[:, None]
        site_x = (i + uniform(hash32_grid(i, j, seed, _ST_JITTER))) * self.spacing
        site_y = (j + uniform(hash32_grid(i, j, seed, _ST_JITTER | 1))) * self.spacing
        radius = self.min_radius + (self.spacing - self.min_radius) * uniform(
            hash32_grid(i, j, seed, _ST_RADIUS)
        )

        shape = (ys.size, xs.size)
        best = np.full(shape, _UNCLAIMED)
        second = np.full(shape, _UNCLAIMED)
        winner = np.zeros(shape, dtype=np.intp)
        for row in iy:
            for col in ix:
                key = (row[:, None], col[None, :])
                dx = cx - site_x[key]
                dy = cy[:, None] - site_y[key]
                if self.blocks:
                    np.abs(dx, out=dx)
                    np.abs(dy, out=dy)
                    np.maximum(dx, dy, out=dx)
                else:
                    dx *= dx
                    dy *= dy
                    dx += dy
                    np.sqrt(dx, out=dx)
                q = dx
                q /= radius[key]
                np.copyto(q, _UNCLAIMED, where=q > 1.0)
                # Use the old best for second place. Strict < keeps the first site on a tie.
                np.copyto(winner, row[:, None] * cols.size + col, where=q < best)
                np.maximum(best, q, out=dy)
                np.minimum(second, dy, out=second)
                np.minimum(best, q, out=best)
        return _Claims(cols, rows, winner, best, second)

    def mix(self, xx, yy, seed: int, pixel_draws: list[np.ndarray]) -> list[np.ndarray]:
        """Mix one or three pixel grain channels with the winning sites' grain."""
        if not xx.size or not yy.size:
            return pixel_draws
        claims = self._claims(xx[0], yy[:, 0], seed)
        if self.softness > 0.0:
            # Rims can fade without softening a bisector; the runner-up supplies that edge.
            edge = np.maximum(claims.best, 1.0 - (claims.second - claims.best))
            t = np.clip((edge - (1.0 - self.softness)) / self.softness, 0.0, 1.0)
            weight = self.amount * (1.0 - t * t * (3.0 - 2.0 * t))
        else:
            weight = np.where(claims.best <= 1.0, self.amount, 0.0)

        a_cell = weight * (1.0 - self.variation)
        a_pixel = weight * self.variation + (1.0 - weight)
        norm = np.sqrt(a_cell * a_cell + a_pixel * a_pixel)

        # Hash each site once per channel. On sparse grids avoid hashing all nine
        # candidates for every sample; only the winning keys need grain.
        if claims.rows.size * claims.cols.size > claims.winner.size:
            keys, winners = np.unique(claims.winner.ravel(), return_inverse=True)
            rows, cols = np.divmod(keys, claims.cols.size)
            sx, sy = claims.cols[cols], claims.rows[rows]
            winners = winners.reshape(claims.winner.shape)
        else:
            sx, sy = claims.cols[None, :], claims.rows[:, None]
            winners = claims.winner

        mixed = []
        for channel, pixel in enumerate(pixel_draws):
            site = gauss_grid(sx, sy, seed, _ST_SITE | (channel << 4)).ravel()[winners]
            mixed.append((a_cell * site + a_pixel * pixel) / norm)
        return mixed
