"""The particle-to-cell pair engines: who reaches a cell, and with what weight.

The cell-centred sampler uses a shared set of ``(value, weight)`` pairs
for moments, totals and quantiles. Each particle contributes to every
cell centre within its kernel. The upstream comparison sampler lives
in ``_pynbody_render``.

- :func:`scatter_pairs` — the pair loop in NumPy.  A particle's cells follow from
  its support (``2h``) and the uniform grid, so one particle touches a rectangular
  block; the blocks of all particles are expanded into flat arrays at once
  (``np.repeat`` plus a mixed-radix decomposition) instead of in a Python loop, and
  nothing is ordered — the caller reduces with a per-entry cell index.
- :func:`kernel_weights` — pynbody's kernel lookup, i.e. the weight of one pair,
  indexed exactly as pynbody's own renderer indexes it.
- :func:`pairs_for_slab` — the entry point the render calls once per slab: it picks
  the compiled engine (``cpp/image/scatter.cpp`` through ``pynbodyext._native``)
  when the extension is built, and otherwise falls back to NumPy.  Both weigh with
  the same kernel table, so the fallback changes the speed and not the answer.
- :func:`native_pair_builder` and :func:`kernel_table` — the compiled path's inputs,
  and its optionality, in one place.

Numbers and shapes only: nothing here looks at the result, the axis model or the
snapshot — that is ``_sph_geometry``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pynbodyext.util.deps import _native_symbol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pynbodyext.calculate.bins.sph_render import _Column

    from .geometry import SlabGrid

__all__ = ["kernel_table", "kernel_weights", "native_pair_builder", "pairs_for_slab", "scale_pairs", "scatter_pairs"]

# Independent per-operation budgets. The output maps, source arrays and
# fallback pair buffers are outside these scratch limits.
_WORKSPACE = 512 * 1024**2
_MIN_IMAGES = 4096
_MIN_SLABS = 8


def scale_pairs(
    cell: np.ndarray, weight: np.ndarray, particle_power: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Recombine extreme weights with the kernel, choosing a binary scale per cell.

    For these inputs the pair loop multiplied the kernel by each particle's
    mantissa alone. A single global scale could erase an unrelated, much
    lighter neighbourhood. Only shift cells near the limits of float64.
    """
    fraction, exponent = np.frexp(weight)
    exponent += particle_power
    peak = np.full(size, np.iinfo(np.int32).min, dtype=np.int32)
    np.maximum.at(peak, cell, exponent)
    peak[peak == np.iinfo(np.int32).min] = 0
    shift = peak - np.clip(peak, -1000, 1000)
    scaled = np.ldexp(fraction, exponent - shift[cell])
    # A sample below machine range still sets a support endpoint.
    underflow = scaled == 0
    scaled[underflow] = np.copysign(np.finfo(float).smallest_subnormal, fraction[underflow])
    return scaled, shift


def pairs_for_slab(
    position: np.ndarray,
    smoothing: np.ndarray,
    support: np.ndarray,
    value: np.ndarray,
    extra: np.ndarray,
    grid: SlabGrid,
    low: int,
    high: int,
    kernel: Any,
    measure: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(cell, value, weight)`` for every particle-cell pair in one slab.

    The compiled kernel does the work of :func:`scatter_pairs` *and* pynbody's
    kernel lookup — the ``result[...] += ...`` loop of its renderer, writing
    pair records instead of sums — and is roughly an order of magnitude faster;
    the NumPy fallback keeps the layer working without the optional extension and
    weighs the pairs with the same lookup in :func:`kernel_weights`.
    """
    builder = native_pair_builder()
    if builder is not None:
        cell, values, weights = builder(
            position,
            smoothing,
            support,
            value,
            extra,
            kernel_table(kernel),
            int(getattr(kernel, "h_power", 3)),
            float(measure),
            list(grid.origins),
            list(grid.widths),
            [len(centre) for centre in grid.centres],
            list(grid.strides),
            int(low),
            int(high),
            0,
        )
        return (np.asarray(cell, dtype=np.intp), np.asarray(values, dtype=float), np.asarray(weights, dtype=float))
    cell, distance, found = scatter_pairs(position, smoothing, support, grid, low, high)
    weight = kernel_weights(np.sqrt(distance), smoothing[found], kernel) * measure * extra[found]
    return cell, value[found], weight


def scatter_pairs(
    position: np.ndarray, smoothing: np.ndarray, support: np.ndarray, grid: SlabGrid, low_row: int, high_row: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every ``(cell, distance², row)`` inside one slab of rows, in NumPy.

    Each particle's cell range comes from its own support (``2h``) and the uniform
    grid, so the block of cells one particle touches is a rectangular range;
    the ranges of all particles are then expanded into flat arrays at once
    (``np.repeat`` and a mixed-radix decomposition) rather than in a Python loop.
    The caller uses per-entry sample indices to perform the reduction.
    The compiled kernel in ``cpp/image/scatter.cpp`` does the same arithmetic.
    """
    centres, origins, widths, strides = grid.centres, grid.origins, grid.widths, grid.strides
    dimensions = len(centres)
    ranges: list[tuple[np.ndarray, np.ndarray]] = []
    for axis in range(dimensions):
        low = np.floor((position[:, axis] - support - origins[axis]) / widths[axis])
        high = np.ceil((position[:, axis] + support - origins[axis]) / widths[axis])
        # Clip to the *grid*, so the cell centres are the real ones; the slab is
        # accounted for when the row index is turned into a cell index below.
        lower_bound = low_row if axis == 0 else 0
        upper_bound = high_row if axis == 0 else len(centres[axis])
        low = np.clip(low, lower_bound, upper_bound)
        high = np.clip(high, lower_bound, upper_bound)
        ranges.append((low.astype(np.intp), high.astype(np.intp)))

    sizes = [high - low for low, high in ranges]
    block = np.prod(np.stack(sizes), axis=0)
    picked = np.flatnonzero(block > 0)
    if not len(picked):
        return (np.empty(0, dtype=np.intp), np.empty(0), np.empty(0, dtype=np.intp))

    per_particle = block[picked]
    total = int(per_particle.sum())
    particle = np.repeat(picked, per_particle)
    within = np.arange(total, dtype=np.intp) - np.repeat(np.cumsum(per_particle) - per_particle, per_particle)

    offsets = []
    radix = np.ones(total, dtype=np.intp)
    for axis in reversed(range(dimensions)):
        size = sizes[axis][particle]
        offsets.append((axis, (within // radix) % size))
        radix = radix * size

    cell = np.zeros(total, dtype=np.intp)
    distance = np.zeros(total, dtype=float)
    for axis, offset in offsets:
        index = ranges[axis][0][particle] + offset
        if axis == 0:
            cell += (index - low_row) * strides[axis]
        else:
            cell += index * strides[axis]
        displacement = centres[axis][index] - position[particle, axis]
        distance += displacement**2

    return cell, distance, particle


@lru_cache(maxsize=1)
def native_pair_builder() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
    """The compiled pair builder, or ``None`` without the optional extension."""
    builder = _native_symbol("scatter_pairs")
    return cast("Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None", builder)


@lru_cache(maxsize=1)
def native_slab_index() -> Any:
    """Return the optional event index on builds that provide it."""
    return _native_symbol("ScatterIndex")


@lru_cache(maxsize=1)
def native_sum_builder() -> Any:
    """Use the optional ordered native reduction only for supported batches."""
    return _native_symbol("scatter_sums")


def additive_builder(columns: list[_Column], images: int, grid: SlabGrid) -> Any:
    """Keep sensitive reductions and exceptional NumPy arithmetic on explicit pairs."""
    from pynbodyext.calculate.bins.statistics import Sum

    if len(grid.shape) != 2 or images < _MIN_IMAGES or native_pair_builder() is None:
        return None
    if any(
        len(col.stats) != 1
        or type(col.stats[0]) is not Sum
        or col.power is not None
        or col.values.dtype not in (np.float32, np.float64)
        for col in columns
    ):
        return None
    policy = np.geterr()
    if policy["under"] != "ignore" or any(
        mode not in ("warn", "ignore") for mode in (policy["over"], policy["invalid"])
    ):
        return None
    return native_sum_builder()


def slab_sums(
    builder: Any,
    columns: list[_Column],
    rows: np.ndarray | slice,
    position: np.ndarray,
    smoothing: np.ndarray,
    support: np.ndarray,
    selected: np.ndarray | slice,
    grid: SlabGrid,
    low: int,
    high: int,
    kernel: Any,
    measure: float,
) -> np.ndarray | None:
    """Gather each selected field once per image, retaining repeated periodic sources."""
    count = len(selected) if isinstance(selected, np.ndarray) else len(range(*selected.indices(len(position))))
    # Include gathered geometry, source indices, fields, output and padded worker scratch.
    width, fields = grid.strides[0], len(columns)
    inputs = count * (5 + 2 * fields)
    output = fields * (high - low) * width
    scratch = 2 * (fields + 8) * max(high - low, width)
    if 8 * (inputs + output + scratch) > _WORKSPACE:
        return None
    source: np.ndarray | slice
    if isinstance(rows, slice):
        # An unshifted contiguous population has a single base offset.
        if isinstance(selected, slice):
            start, stop, _ = selected.indices(len(position))
            source = slice(rows.start + start, rows.start + stop)
        else:
            source = selected + rows.start
    else:
        source = rows[selected]
    ones = np.broadcast_to(1.0, count)
    try:
        totals = builder(
            position[selected],
            smoothing[selected],
            support[selected],
            [col.values[source] for col in columns],
            [ones if col.weights is None else col.weights[source] for col in columns],
            kernel_table(kernel),
            int(getattr(kernel, "h_power", 3)),
            float(measure),
            list(grid.origins),
            list(grid.widths),
            list(grid.shape),
            list(grid.strides),
            low,
            high,
            check_overflow=True,
        )
    except (OverflowError, MemoryError):
        # Replay exceptional products through NumPy to retain warning policy.
        return None
    return np.asarray(totals)


def _index_for_slabs(first: np.ndarray, stop: np.ndarray, slabs: list[tuple[int, int]]) -> Any:
    """Pay for events only when enough sparse scans can be removed."""
    n, count = len(first), len(slabs)
    if n < _MIN_IMAGES or count < _MIN_SLABS or native_pair_builder() is None:
        return None
    factory = native_slab_index()
    if factory is None:
        return None
    # Bound native events, temporary spans, the bitset and one selection.
    # The native constructor also enforces the limit for direct callers.
    if 16 * (n + count) + 4 + 8 * ((n + 63) // 64) > _WORKSPACE:
        return None
    try:
        ends = np.fromiter((high for _, high in slabs), dtype=np.intp, count=count)
        # A half-open interval reaches [low, high) if first < high and
        # stop > low. Empty intervals only make this estimate conservative.
        rows = slabs[-1][1]
        starts = np.bincount(first, minlength=rows + 1).cumsum()[ends - 1]
        expired = np.bincount(stop, minlength=rows + 1).cumsum()[np.r_[0, ends[:-1]]]
        if (starts - expired).sum() * 2 >= n * count:
            return None
        return factory(first, stop, ends)
    except (MemoryError, OverflowError):
        return None


def slab_selections(
    first: np.ndarray, stop: np.ndarray, slabs: list[tuple[int, int]], *, projected: bool
) -> Iterator[tuple[int, int, np.ndarray | slice]]:
    """Select periodic *image* ordinals, never deduplicating their source IDs."""
    index = _index_for_slabs(first, stop, slabs) if projected else None
    del first, stop
    for low, high in slabs:
        selected: np.ndarray | slice = slice(None)
        if index is not None:
            try:
                ordered = index.next()
            except MemoryError:
                index = None
            else:
                if ordered.size and ordered[-1] - ordered[0] + 1 == ordered.size:
                    selected = slice(int(ordered[0]), int(ordered[-1]) + 1)
                else:
                    selected = ordered
                del ordered
        yield low, high, selected


def kernel_table(kernel: Any) -> np.ndarray:
    """Share pynbody's sample table, promoting individual samples inside the compiled loop.

    Passing the table — rather than a kernel id — keeps the kernel definition on the
    Python side: the C loop indexes the same numbers pynbody's renderer indexes.
    """
    return np.asarray(kernel.get_samples())


def kernel_weights(distance: np.ndarray, smoothing: np.ndarray, kernel: Any) -> np.ndarray:
    r"""``W(distance, h)`` for a grid of separations and a matching grid of ``h``.

    The kernel is indexed exactly as pynbody's renderer indexes it — its own
    lookup table, ``index = len(table) * d²/(2h)²``, zero beyond — so a quantile
    weighs its neighbours with the very weights the kernel sums use, whether the
    kernel is three-dimensional or the projected one.  (The C kernel in
    ``cpp/image/scatter.cpp`` does this same indexing.)
    """
    # pynbody caches the sample table per kernel and *not* per dtype, and its C
    # renderer asks for it as float32 — so ask for the same thing it will, or a
    # later kernel sum trips over a float64 table.
    samples = np.asarray(kernel.get_samples(), dtype=float)
    index = ((distance / smoothing) ** 2 / 4.0 * len(samples)).astype(np.intp)
    inside = index < len(samples)
    table = samples[np.clip(index, 0, len(samples) - 1)]
    return np.where(inside, table, 0.0) / smoothing ** int(getattr(kernel, "h_power", 3))
