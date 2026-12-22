"""Batch Cartesian queries and conserve each source over the complete target grid."""

from __future__ import annotations

from itertools import product
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from ._interpolation_weights import accumulate, sample, sample_many

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import BinaryIO

    from .interpolation import MeshFields

_Weights = tuple[np.ndarray, np.ndarray, np.ndarray]
_Axes = tuple[np.ndarray, ...]
_Region = tuple[slice, ...]


def _positive(value: Any) -> int:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("Use positive integer resolution, block_shape and batch_size.")
    return int(value)


class _Stencils:
    """Replay sequential CSR batches from scratch or a bounded prefix in memory."""

    def __init__(self, model: MeshFields, scratch: BinaryIO | None, cache_bytes: int) -> None:
        self.geometry = model.geometry
        self.scratch = scratch
        self.remaining = cache_bytes
        self.saved: dict[int, _Weights] = {}
        if scratch is not None and scratch.seek(0, 2) != 0:
            raise ValueError("Use an empty seekable binary scratch file.")

    def store(self, number: int, csr: _Weights) -> None:
        if self.scratch is not None:
            # Row counts are known from the block traversal. The last offset
            # is the length of both the index and coefficient arrays.
            for a in csr:
                if self.scratch.write(a.data.cast("B")) != a.nbytes:
                    raise OSError("Short write to mesh scratch file.")
        elif self.remaining > 0:
            size = sum(a.nbytes for a in csr) + 512
            if size <= self.remaining:
                self.saved[number] = csr
                self.remaining -= size

    def _read(self, count: int, dtype: Any) -> np.ndarray:
        assert self.scratch is not None
        data = self.scratch.read(count * np.dtype(dtype).itemsize)
        if len(data) != count * np.dtype(dtype).itemsize:
            raise OSError("Truncated mesh scratch file.")
        return np.frombuffer(data, dtype=dtype)

    def load(self, number: int, xyz: np.ndarray) -> _Weights:
        if self.scratch is not None:
            offsets = self._read(len(xyz) + 1, np.intp)
            size = int(offsets[-1])
            if not 0 <= size <= len(xyz) * max(4, len(self.geometry._index.sites)):
                raise ValueError("Invalid mesh scratch offsets.")
            return offsets, self._read(size, np.intp), self._read(size, np.float64)
        if number in self.saved:
            return self.saved.pop(number)
        return self.geometry.weights(xyz)


class _Deposits:
    """Index unsupported sites by destination block, with stable ordering within a voxel."""

    def __init__(self, plan: MeshGrid, block: tuple[int, ...], missing: np.ndarray):
        index = plan.model.geometry._index
        ids = np.flatnonzero(missing)
        xyz = index.sites[ids]
        if index.side is not None:
            # A subtract/add round trip can move an exact internal edge one
            # ulp into the preceding voxel. Translate only out-of-box sites.
            for x, e, period in zip(xyz.T, plan.edges, index.side, strict=True):
                outside = (x < e[0]) | (x >= e[-1])
                q = x[outside]
                x[outside] = np.where(q == e[-1], e[0], (q - e[0]) % period + e[0])
        cell = tuple(
            np.clip(np.searchsorted(e, q, side="right") - 1, 0, len(e) - 2)
            for e, q in zip(plan.edges, xyz.T, strict=True)
        )
        counts = tuple((n + b - 1) // b for n, b in zip(plan.shape, block, strict=True))
        target = np.ravel_multi_index(tuple(i // b for i, b in zip(cell, block, strict=True)), counts)
        order = np.argsort(target, kind="stable")
        self.blocks = target[order]
        self.ids = ids[order]
        self.cell = tuple(i[order] for i in cell)
        self.dv = np.prod([w[i] for w, i in zip(plan.widths, self.cell, strict=True)], axis=0)

    def add(self, block_id: int, region: _Region, output: np.ndarray, mass: np.ndarray) -> None:
        start, stop = np.searchsorted(self.blocks, (block_id, block_id + 1))
        if start == stop:
            return
        local = tuple(i[start:stop] - s.start for i, s in zip(self.cell, region, strict=True))
        selected = mass[self.ids[start:stop]]
        density = selected / self.dv[start:stop]
        if not np.isfinite(density).all() or np.any((selected > 0) & (density == 0)):
            raise ValueError("Unresolved mass in a coarse voxel. Rescale the source or grid.")
        # Scatter one row of density contributions with unit scale. A coarse
        # voxel can receive millions of deposits across a wide mass range.
        cells = np.ravel_multi_index(local, output.shape)
        row = (np.array([0, len(cells)], dtype=np.intp), cells, density)
        accumulate(row, np.ones(1), output.ravel(), np.zeros(output.size))


class MeshGrid:
    """A fixed physical grid. Only the current target block is materialized."""

    def __init__(self, model: MeshFields, edges: _Axes, periodic: bool, conservative: bool) -> None:
        self.model = model
        self.edges = edges
        self.periodic = periodic
        self.shape = tuple(len(e) - 1 for e in edges)
        if prod(self.shape) > np.iinfo(np.intp).max:
            raise ValueError("Grid index range exceeds platform limits.")
        self.widths = tuple(np.diff(e) for e in edges)
        self._mid = tuple(e[:-1] + w / 2 for e, w in zip(edges, self.widths, strict=True))
        self.units = {k: model[k].site_values.units for k in model.names}
        self._masses = {k: mass for k in model.names if conservative and (mass := model[k]._mass) is not None}
        for axis in (*self.edges, *self.widths):
            axis.flags.writeable = False

    def _regions(self, block: tuple[int, ...]) -> Iterator[_Region]:
        for starts in product(*(range(0, n, b) for n, b in zip(self.shape, block, strict=True))):
            yield tuple(slice(i, min(i + b, n)) for i, b, n in zip(starts, block, self.shape, strict=True))

    def _centers(self, region: _Region, batch: int) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
        mid = tuple(a[s] for a, s in zip(self._mid, region, strict=True))
        widths = tuple(a[s] for a, s in zip(self.widths, region, strict=True))
        shape = tuple(map(len, mid))
        count = prod(shape)
        for start in range(0, count, batch):
            stop = min(count, start + batch)
            indices = np.unravel_index(np.arange(start, stop), shape)
            xyz = np.column_stack([a[i] for a, i in zip(mid, indices, strict=True)])
            dv = np.prod([a[i] for a, i in zip(widths, indices, strict=True)], axis=0)
            if not np.all(np.isfinite(dv) & (dv > 0)):
                raise ValueError("Voxel volumes must be finite and positive.")
            yield slice(start, stop), xyz, dv

    def _support(self, block: tuple[int, ...], batch: int, cache: _Stencils) -> np.ndarray:
        norm = np.zeros(len(self.model.geometry._index.sites))
        correction = np.zeros_like(norm)
        number = 0
        for region in self._regions(block):
            for _, xyz, dv in self._centers(region, batch):
                csr = self.model.geometry.weights(xyz)
                accumulate(csr, dv, norm, correction)
                cache.store(number, csr)
                number += 1
        if cache.scratch is not None:
            cache.scratch.seek(0)
        return norm

    def blocks(
        self,
        *,
        block_shape: tuple[int, ...] = (32, 32, 32),
        batch_size: int = 4096,
        scratch: BinaryIO | None = None,
        cache_bytes: int = 64 << 20,
    ) -> Iterator[tuple[_Region, dict[str, np.ndarray]]]:
        """Yield disjoint xyz blocks in C order. Exhaust the iterator to verify all mass budgets."""
        block = tuple(map(_positive, block_shape))
        if len(block) != 3 or type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("Supply three positive block dimensions and a nonnegative cache size.")
        batch = _positive(batch_size)
        cache = _Stencils(self.model, scratch if self._masses else None, cache_bytes)
        values = {name: np.asarray(self.model[name].site_values) for name in self.units}
        fallback = None
        if self._masses:
            norm = self._support(block, batch, cache)
            if not np.isfinite(norm).all():
                raise ValueError("Unresolved mass support. Rescale the source or grid.")
            if np.any(norm == 0):
                fallback = _Deposits(self, block, norm == 0)
            for name, mass in self._masses.items():
                with np.errstate(over="ignore", under="ignore"):
                    amp = np.divide(mass, norm, out=np.zeros_like(norm), where=norm > 0)
                if np.any((mass > 0) & (norm > 0) & (amp == 0)) or not np.isfinite(amp).all():
                    raise ValueError("Unresolved mass support. Rescale the source or grid.")
                values[name] = amp

        columns = tuple(values.values())
        totals = np.zeros(len(self._masses))
        correction = np.zeros_like(totals)
        number = 0
        for block_id, region in enumerate(self._regions(block)):
            shape = tuple(s.stop - s.start for s in region)
            output = {k: np.empty(shape) for k in values}
            if fallback is not None:
                for name, mass in self._masses.items():
                    output[name].fill(0)
                    fallback.add(block_id, region, output[name], mass)
            for rows, xyz, dv in self._centers(region, batch):
                csr = cache.load(number, xyz)
                number += 1
                samples = sample_many(csr, columns) if len(columns) > 1 else sample(csr, columns[0])[None, :]
                for key, result in zip(values, samples, strict=True):
                    dest = output[key].reshape(-1)[rows]
                    if key in self._masses:
                        result[np.diff(csr[0]) == 0] = 0
                        if fallback is not None:
                            result[:] += dest
                    dest[:] = result
                for i, name in enumerate(self._masses):
                    increment = float(np.sum(output[name].reshape(-1)[rows] * dv)) - correction[i]
                    total = totals[i] + increment
                    correction[i] = (total - totals[i]) - increment
                    totals[i] = total
            yield region, output
        for actual, (name, mass) in zip(totals, self._masses.items(), strict=True):
            if not np.isclose(actual, mass.sum(), atol=0, rtol=2e-12):
                raise ValueError(f"The grid cannot represent the input mass for {name}. Rescale the source or grid.")
