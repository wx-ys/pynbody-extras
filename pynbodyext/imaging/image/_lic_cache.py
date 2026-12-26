"""Explicit, single-entry storage for native steady LIC geometry."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from pynbodyext.util import deps


@dataclass(frozen=True)
class _Entry:
    key: tuple[str, int, float]
    field: np.ndarray
    sites: np.ndarray | None
    plan: Any
    size: int


class LICCache:
    """Retain one set of steady streamlines for repeated image or panel calls.

    Parameters
    ----------
    max_bytes : int, optional
        Maximum retained array storage, including the detector snapshot.
        Defaults to 256 MiB. Zero disables retention.

    Notes
    -----
    Reuse one instance for the same field, steps and step size. Classic,
    enhanced and OLIC share dense paths. Fast LIC uses a separate geometry.
    FROLIC also requires identical droplet locations. A miss replaces the
    previous geometry if the new one fits. Temporary arrays and returned
    images are outside the budget. No path buffers are retained without
    the corresponding native extension. Use separate caches for concurrent
    callers. Clear the cache when finished with a view.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import LICCache, line_integral_convolution
    >>> cache = LICCache()
    >>> u = np.ones((6, 10))
    >>> a = line_integral_convolution(u, 0 * u, seed=1, cache=cache)
    >>> b = line_integral_convolution(u, 0 * u, seed=2, cache=cache)
    >>> assert not np.array_equal(a.data, b.data)
    >>> cache.clear()
    """

    def __init__(self, max_bytes: int = 256 * 1024**2) -> None:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, (int, np.integer))
            or not 0 <= max_bytes <= sys.maxsize
        ):
            raise ValueError("max_bytes must be a nonnegative integer that fits a platform index.")
        self._max_bytes = int(max_bytes)
        self._entry: _Entry | None = None
        self._hits = self._misses = 0

    @property
    def max_bytes(self) -> int:
        """Return the configured limit on retained array bytes."""
        return self._max_bytes

    @property
    def nbytes(self) -> int:
        """Return retained path, field and droplet array bytes."""
        return self._entry.size if self._entry is not None else 0

    @property
    def hits(self) -> int:
        """Return the number of matching geometry requests since the last clear."""
        return self._hits

    @property
    def misses(self) -> int:
        """Return the number of unmatched geometry requests since the last clear."""
        return self._misses

    def clear(self) -> None:
        """Release retained geometry and reset both counters."""
        self._entry = None
        self._hits = self._misses = 0

    def _lookup(
        self, kind: str, field: np.ndarray, steps: int, step: float, sites: np.ndarray | None = None
    ) -> tuple[Any, int]:
        entry = self._entry
        # _prepare constructs contiguous complex128 buffers and canonicalizes
        # invalid pixels. Compare all bits, including holes, without hashing.
        if (
            entry is not None
            and entry.key == (kind, steps, step)
            and np.array_equal(entry.field.view(np.uint64), field.view(np.uint64))
            and (sites is None or (entry.sites is not None and np.array_equal(entry.sites, sites)))
        ):
            self._hits += 1
            return entry.plan, 0
        self._misses += 1
        budget = self.max_bytes - field.nbytes - (0 if sites is None else sites.nbytes)
        return None, max(0, budget)

    def _retain(
        self, plan: Any, kind: str, field: np.ndarray, steps: int, step: float, sites: np.ndarray | None = None
    ) -> None:
        size = plan.nbytes + field.nbytes + (0 if sites is None else sites.nbytes)
        if size <= self.max_bytes:
            self._entry = _Entry((kind, steps, step), field.copy(), None if sites is None else sites.copy(), plan, size)

    def _paths(self, field: np.ndarray, steps: int, step: float, sites: np.ndarray | None = None) -> Any:
        kind = "dense" if sites is None else "sparse"
        plan, budget = self._lookup(kind, field, steps, step, sites)
        if plan is None and budget:
            build = deps._native_symbol("lic_paths")
            if build is not None:
                plan = build(field, steps, step, sites, budget)
                if plan is not None:
                    self._retain(plan, kind, field, steps, step, sites)
        return plan
