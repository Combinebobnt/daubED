"""A canvas-anchored Voronoi mosaic with exact, full-cell colour reductions.

A site's pixel lies inside its own grid block. A pixel is therefore at most
sqrt(2) * (size-1) from some site, while a block three indices away is at
least 2*size+1 away in one axis. The same two-block bound limits both the
nearest-site search and the donors of a winning site. Output tiles can be
sampled, but their donors cannot: a cropped or fit-zoom preview must use the
same cell colours as Apply, including pixels outside the selection.
"""

from collections import OrderedDict

import numpy as np

from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.noise import hash32_grid
from daubed.core.options import IntOption
from daubed.core.progress import Progress, check_cancelled
from daubed.core.rounding import round_half_even as _round_even
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Operation
from daubed.ops.kernel import kernel_window, write_rect_for

_REACH = 2
_TILE = 256
_DONOR_TILE = 256
_TILE_PROGRESS = 1024
_CACHE_LIMIT = 16384
_LABEL_SPAN = 128
_LABEL_LIMIT = 256

_OPTIONS = (
    IntOption(
        "cell_size",
        "Cell Size",
        2,
        64,
        8,
        suffix=" px",
        slider=True,
        tip="Nominal spacing of cell centres, not the width of every cell.",
    ),
    IntOption(
        "irregularity",
        "Irregularity",
        0,
        100,
        75,
        suffix=" %",
        slider=True,
        tip="0 keeps centres on a regular grid. At 100 a centre can land anywhere in its own grid "
            "block.",
    ),
    IntOption(
        "seed",
        "Seed",
        0,
        99999,
        1,
        slider=True,
        randomize_on_open=True,
        tip="The same seed gives the same layout at the same settings and canvas size. "
        "It has no effect at 0% Irregularity. A new one is picked each time this dialog opens.",
    ),
)


def _sites(width, height, size, irregularity, seed, cols, rows):
    """One integer pixel centre per (possibly clipped) block, in canvas coordinates."""
    def position(block, length, stream):
        start = block * size
        travel = np.minimum(size, length - start) - 1
        span = (travel * irregularity + 50) // 100
        lo = (travel - span) // 2
        word = hash32_grid(cols, rows, seed, stream)
        return (start + lo + ((word * (span + 1).astype(np.uint64)) >> np.uint64(32))).astype(
            np.int32
        )

    return position(cols, width, 0x500), position(rows, height, 0x501)


class _SiteWindow:
    """Tile-local row-major IDs for the sites any output or donor can see."""

    def __init__(self, canvas, rect, step, size, irregularity, seed):
        self.size = size
        pad = 3 * _REACH  # output to owner, owner to donor, donor to its candidates
        self.left = max(0, rect.x // size - pad)
        self.top = max(0, rect.y // size - pad)
        last_x = rect.x + ((rect.w - 1) // step) * step
        last_y = rect.y + ((rect.h - 1) // step) * step
        self.right = min((canvas.w - 1) // size, last_x // size + pad)
        self.bottom = min((canvas.h - 1) // size, last_y // size + pad)
        self.columns = self.right - self.left + 1
        self.rows = self.bottom - self.top + 1
        self.x, self.y = _sites(
            canvas.w, canvas.h, size, irregularity, seed,
            np.arange(self.left, self.right + 1, dtype=np.int32)[None, :],
            np.arange(self.top, self.bottom + 1, dtype=np.int32)[:, None],
        )

    def _owners(self, rect, step):
        x = np.arange(rect.x, rect.right, step, dtype=np.int32)
        y = np.arange(rect.y, rect.bottom, step, dtype=np.int32)
        col = x // self.size - self.left
        row = y // self.size - self.top
        closest = np.full((y.size, x.size), np.iinfo(np.int32).max, dtype=np.int32)
        owner = np.empty_like(closest)
        distance = np.empty_like(closest)
        delta = np.empty_like(closest)
        # Clipping repeats a border site without changing the order of distinct IDs.
        cols = [np.clip(col + i, 0, self.columns - 1) for i in range(-_REACH, _REACH + 1)]
        for j in range(-_REACH, _REACH + 1):
            rows = np.clip(row + j, 0, self.rows - 1)[:, None]
            for cols_at_offset in cols:
                np.subtract(self.x[rows, cols_at_offset], x, out=distance)
                np.square(distance, out=distance)
                np.subtract(self.y[rows, cols_at_offset], y[:, None], out=delta)
                np.square(delta, out=delta)
                distance += delta
                np.copyto(owner, rows * self.columns + cols_at_offset, where=distance < closest)
                np.minimum(closest, distance, out=closest)
        return owner

    def donor_rect(self, owners, canvas):
        row, col = np.divmod(owners, self.columns)
        x = max(0, (self.left + int(col.min()) - _REACH) * self.size)
        y = max(0, (self.top + int(row.min()) - _REACH) * self.size)
        right = min(canvas.w, (self.left + int(col.max()) + _REACH + 1) * self.size)
        bottom = min(canvas.h, (self.top + int(row.max()) + _REACH + 1) * self.size)
        return Rect(x, y, right - x, bottom - y)


def _donor_owners(sites, rect):
    return sites._owners(rect, 1)


def _tiles(rect, span):
    return (
        Rect(x, y, min(span, rect.right - x), min(span, rect.bottom - y))
        for y in range(rect.y, rect.bottom, span)
        for x in range(rect.x, rect.right, span)
    )


def _aligned_chunks(rect):
    """Clip the regular cache grid to the exact donor box, never reading past it."""
    span = _LABEL_SPAN
    return [rect.intersect(Rect(x, y, span, span))
            for y in range(rect.y // span * span, rect.bottom, span)
            for x in range(rect.x // span * span, rect.right, span)]


def _tile_count(rect, span):
    return ((rect.w + span - 1) // span) * ((rect.h + span - 1) // span)


def _modes(pairs, counts, size):
    # Merge chunk counts before choosing a winner. Low bytes favour the lowest index on a tie.
    order = np.argsort(pairs)
    keys = pairs[order]
    runs = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    totals = np.add.reduceat(counts[order], runs, dtype=np.int64)
    owner, index = np.divmod(keys[runs], 256)
    best = np.zeros(size, dtype=np.int64)
    np.maximum.at(best, owner, totals * 256 + 255 - index)
    return (255 - best % 256).astype(np.uint8)


class _Crystallizer:
    def __init__(self, document, values):
        self.source = document.active_layer.pixels
        self.canvas = document.rect
        self.selection = document.selection
        self.settings = [opt.clamp(values.get(opt.name, opt.default)) for opt in _OPTIONS]

    def _scan(self, sites, desired, advance, labels):
        donor_rect = sites.donor_rect(desired, self.canvas)
        chunks = (
            list(_tiles(donor_rect, _DONOR_TILE)) if labels is None else _aligned_chunks(donor_rect)
        )
        local = np.full(sites.columns * sites.rows, -1, dtype=np.int32)
        local[desired] = np.arange(len(desired), dtype=np.int32)
        indexed = self.source.ndim == 2
        if indexed:
            pairs, counts = [], []
        else:
            sums = np.zeros((5, len(desired)), dtype=np.int64)

        for i, chunk in enumerate(chunks, 1):
            check_cancelled()
            owners = local[self._classify(sites, chunk, labels)]
            wanted = owners >= 0
            ids = owners[wanted]
            pixels = self.source[chunk.slices()][wanted]
            if indexed:
                keys, frequency = np.unique(ids * 256 + pixels, return_counts=True)
                pairs.append(keys)
                counts.append(frequency)
            else:
                alpha = pixels[:, 3].astype(np.uint16)
                sums[0] += np.bincount(ids, minlength=len(desired))
                # Each weighted bincount sums at most 256**2 * 255**2, exactly in float64.
                for out, weights in zip(
                    sums[1:], (alpha, *(pixels[:, c] * alpha for c in range(3)))
                ):
                    out += np.bincount(ids, weights, minlength=len(desired)).astype(np.int64)
            if advance is not None:
                advance(i, len(chunks))
        check_cancelled()

        if indexed:
            return _modes(np.concatenate(pairs), np.concatenate(counts), len(desired))
        n, alpha_sum = sums[:2]
        alpha = _round_even(alpha_sum, n)
        rgb = _round_even(sums[2:], np.maximum(alpha_sum, 1))
        rgb[:, alpha == 0] = 0
        return np.vstack((rgb, alpha)).T.astype(np.uint8)

    def _classify(self, sites, chunk, labels):
        if labels is None:
            return _donor_owners(sites, chunk)
        key = chunk
        cached = labels.get(key)
        if cached is None:
            x = chunk.x // _LABEL_SPAN * _LABEL_SPAN
            y = chunk.y // _LABEL_SPAN * _LABEL_SPAN
            full = Rect(x, y, _LABEL_SPAN, _LABEL_SPAN).intersect(self.canvas)
            cached = labels.get(full)
            if cached is not None:
                key = full
                sub = chunk.translated(-x, -y).slices()
                cached = tuple(axis[sub] for axis in cached)
        if cached is None:
            owners = _donor_owners(sites, chunk)
            row, col = np.divmod(owners, sites.columns)
            labels[chunk] = sites.top + row, sites.left + col
            if len(labels) > _LABEL_LIMIT:
                labels.popitem(last=False)
            return owners
        labels.move_to_end(key)
        row, col = cached
        return (row - sites.top) * sites.columns + col - sites.left

    def _fills(self, sites, desired, advance, cache, labels):
        if cache is None:
            return self._scan(sites, desired, advance, labels)
        row, col = np.divmod(desired, sites.columns)
        columns = (self.canvas.w + sites.size - 1) // sites.size
        keys = ((row.astype(np.int64) + sites.top) * columns + col + sites.left).tolist()
        known = [cache.get(key) for key in keys]
        missing = np.array([value is None for value in known])
        if missing.any():
            new = iter(self._scan(sites, desired[missing], advance, labels))
            for i in np.flatnonzero(missing):
                # Store a colour, not a view retaining the whole reduction array.
                known[i] = cache[keys[i]] = next(new).copy()
            while len(cache) > _CACHE_LIMIT:
                cache.popitem(last=False)
        return np.asarray(known, dtype=np.uint8)

    def render(self, rect, step=1, progress=None):
        check_cancelled()
        original = self.source[rect.y:rect.bottom:step, rect.x:rect.right:step]
        final = np.empty_like(original)
        span = max(1, _TILE // step) * step
        total_tiles = _tile_count(rect, span)
        # Large cells have the most overlap between tiles. Only cache complete fills for this
        # render.
        cache = OrderedDict() if total_tiles > 1 and self.settings[0] >= 16 else None
        # For the widest halos, remember classified chunks in canvas coordinates (at most 32 MiB).
        labels = OrderedDict() if total_tiles > 1 and self.settings[0] >= 32 else None
        total = total_tiles * _TILE_PROGRESS + 1
        if progress is not None:
            progress.report(0, total)

        def placed(window, region, sampling=1):
            selection = self.selection
            writable = None
            if selection is not None:
                if selection.coverage is not None:
                    writable = selection.coverage_window(region, step=sampling) > 0
                else:
                    writable = selection.window(region, step=sampling)
            if writable is not None and not writable.any():
                return window
            sites = _SiteWindow(self.canvas, region, sampling, *self.settings)
            owners = sites._owners(region, sampling)
            if writable is not None:
                owners = owners[writable]
            desired, lookup = np.unique(owners.ravel(), return_inverse=True)
            fills = self._fills(sites, desired, advance, cache, labels)[lookup]
            if writable is None:
                return fills.reshape(window.shape)
            candidate = window.copy()
            candidate[writable] = fills
            return candidate

        def report_chunk(done, chunks):
            # Leave the end of the tile's share for staging its masked output.
            progress.report(index * _TILE_PROGRESS + done * (_TILE_PROGRESS - 1) // chunks, total)

        advance = report_chunk if progress is not None else None
        for index, tile in enumerate(_tiles(rect, span)):
            check_cancelled()
            candidate = kernel_window(
                self.source,
                placed,
                radius=0,
                edge=EdgeBehaviour.CLAMP,
                doc_rect=self.canvas,
                selection=self.selection,
                rect=tile,
                step=step,
            )
            x, y = (tile.x - rect.x) // step, (tile.y - rect.y) // step
            final[y:y + candidate.shape[0], x:x + candidate.shape[1]] = candidate
            if progress is not None:
                progress.report((index + 1) * _TILE_PROGRESS, total)
        check_cancelled()
        return final


class CrystallizeOperation(Operation):
    name = "crystallize"
    title = "Crystallize..."
    icon = "effect-crystallize"
    status_tip = (
        "Fill irregular cells with the image's average colours or most common palette indices."
    )
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    help_page = "09-changing-the-whole-image"
    presets = True
    long_running = True
    pointwise_window = True

    def options_schema(self):
        return _OPTIONS

    def preview_window(self, values, document):
        return _Crystallizer(document, values).render

    def apply(self, document, values, progress: Progress) -> bool:
        index = document.active_index
        layer = document.active_layer
        render = _Crystallizer(document, values)
        rect = write_rect_for(render.canvas, render.selection)
        if rect.is_empty:
            return False
        staged = render.render(rect, progress=progress)
        original = layer.pixels[rect.slices()]
        changed = not np.array_equal(staged, original)
        before = layer.clone_content() if changed else None
        total = _tile_count(rect, _TILE) * _TILE_PROGRESS + 1
        progress.report(total, total)
        check_cancelled()
        if not changed:
            return False
        original[:] = staged
        layer.touch()
        commands.record_snapshot(document, before, index, description="Crystallize")
        return True
