"""Schedule upstream projections by field, retaining the original per-pixel arithmetic."""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.calculate.bins.statistics import RMS, Sum

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pynbodyext.calculate.bins.sph_render import _Column


def worker_count(value: int | None) -> int:
    """Bound automatic concurrency. An explicit limit is still capped by the job count."""
    if value is None:
        return min(4, os.cpu_count() or 1)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("workers must be a positive integer or None.")
    return int(value)


@dataclass(slots=True)
class _Support:
    source: np.ndarray | None
    valid: np.ndarray
    dtype: np.dtype
    uses: int = 0
    total: np.ndarray | None = None

    def matches(self, weight: np.ndarray | None, valid: np.ndarray, dtype: np.dtype) -> bool:
        if self.dtype != dtype or not np.array_equal(self.valid, valid):
            return False
        return self.source is weight or (
            self.source is not None and weight is not None and np.array_equal(self.source, weight)
        )


def _scaled(a: np.ndarray | None, support: _Support) -> tuple[np.ndarray, int]:
    # Use exactly the upstream comparison's common powers of two before
    # float32 accumulation, including the exponent of implicit unit weights.
    out = support.valid.astype(support.dtype) if a is None else np.where(support.valid, a, 0.0)
    exponent = int(np.frexp(np.max(np.abs(out), initial=0.0))[1])
    np.ldexp(out, -exponent, out=out)
    return out, exponent


@dataclass(slots=True)
class _Projection:
    support: _Support
    values: np.ndarray | None = None
    squared: bool = False
    normalized: bool = False
    fields: list[np.ndarray] | None = None

    def collect(self, raw: tuple[np.ndarray, int, int]) -> None:
        """Finish one field in request order and release scratch space at last use."""
        data, ev, ew = raw
        if self.fields is None:
            self.support.total = data
        elif not self.normalized:
            self.fields.append(np.ldexp(data.astype(float), ev + ew))
        else:
            assert self.support.total is not None
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = data / self.support.total
                if self.squared:
                    ratio = np.sqrt(ratio)
                self.fields.append(np.ldexp(ratio, ev))
            self.support.uses -= 1
            if not self.support.uses:
                self.support.total = None

    def evaluate(self, render: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, int, int]:
        weight, ew = _scaled(self.support.source, self.support)
        if self.values is None:
            return render(weight).astype(float), 0, ew
        values, ev = _scaled(self.values, self.support)
        if self.squared:
            np.multiply(values, values, out=values)
        # A registered transform may return float32 with float64 weights.
        if values.dtype == weight.dtype:
            np.multiply(values, weight, out=values)
        else:
            values = values * weight
        del weight
        return render(values), ev, ew


def batch(
    columns: Sequence[_Column], render: Callable[[np.ndarray], np.ndarray], workers: int
) -> list[list[np.ndarray]]:
    """Share denominator jobs only within this already validated batch."""
    supports: list[_Support] = []
    jobs: list[_Projection] = []
    outputs: list[list[np.ndarray]] = []
    for col in columns:
        valid = np.isfinite(col.values)
        if col.weights is not None:
            valid &= np.isfinite(col.weights)
        # The original unweighted projection used ones_like(values).
        dtype = np.result_type(col.values if col.weights is None else col.weights, 0.0)
        support = next((s for s in supports if s.matches(col.weights, valid, dtype)), None)
        if support is None:
            support = _Support(col.weights, valid, dtype)
            supports.append(support)
        fields: list[np.ndarray] = []
        for stat in col.stats:
            normalized = not isinstance(stat, Sum)
            if normalized:
                if not support.uses:
                    jobs.append(_Projection(support))
                support.uses += 1
            jobs.append(_Projection(support, col.values, isinstance(stat, RMS), normalized, fields))
        outputs.append(fields)

    # Independent render buffers, no particle-level reassociation. Collect
    # into local rows only. The caller publishes them once all jobs succeed.
    limit = min(workers, len(jobs))
    if limit <= 1:
        for job in jobs:
            job.collect(job.evaluate(render))
        return outputs

    policy, callback = np.geterr(), np.geterrcall()

    def init_worker() -> None:
        np.seterr(**policy)
        np.seterrcall(callback)

    with ThreadPoolExecutor(max_workers=limit, thread_name_prefix="sph", initializer=init_worker) as pool:
        # Bound completed but unconsumed volumes even if the first job stalls.
        pending = deque(pool.submit(job.evaluate, render) for job in jobs[:limit])
        for i, job in enumerate(jobs):
            job.collect(pending.popleft().result())
            if i + limit < len(jobs):
                pending.append(pool.submit(jobs[i + limit].evaluate, render))
    return outputs
