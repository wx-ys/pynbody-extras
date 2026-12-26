"""Oriented line integral convolution and its sparse disk approximation.

See Wegenkittl, Gröller & Purgathofer (1997), doi:10.1109/CA.1997.601035,
and Wegenkittl & Gröller (1997), Fast Oriented Line Integral Convolution,
sections 2–4. Both implementations here use Bernoulli droplets and fixed
pixel arc lengths so that brightness encodes orientation only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.util import deps

from ._lic_core import _direction, _sample

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._lic_cache import LICCache


def _walk(field: np.ndarray, x: np.ndarray, y: np.ndarray, steps: int, step: float) -> Iterator[tuple[int, np.ndarray]]:
    """Yield signed offsets and midpoint-integrated positions, including each origin once."""
    origin = x + 1j * y
    yield 0, origin
    initial = _direction(field[y, x])
    for sign in (-1, 1):
        pos, tangent = origin, initial
        for k in range(1, steps + 1):
            mid = pos + (sign * step / 2) * tangent
            pos = pos + (sign * step) * _direction(_sample(field, mid))
            tangent = _direction(_sample(field, pos))
            alive = np.isfinite(tangent)
            if not alive.any():
                break
            yield sign * k, np.where(alive, pos, np.nan)


def _disks(output: np.ndarray, points: np.ndarray, intensity: float) -> None:
    """Rasterize radius-one disks with a one-pixel antialiased rim, keeping the brightest overlap."""
    points = points[np.isfinite(points)]
    x, y = np.rint(points.real).astype(np.intp), np.rint(points.imag).astype(np.intp)
    ny, nx = output.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            i, j = x + dx, y + dy
            distance = np.hypot(i - points.real, j - points.imag)
            inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (distance < 1.5)
            coverage = np.minimum(1, 1.5 - distance[inside])
            np.maximum.at(output, (j[inside], i[inside]), intensity * coverage)


def oriented_lic(
    field: np.ndarray, steps: int, step: float, seed: int, density: float, *, fast: bool, cache: LICCache | None = None
) -> np.ndarray:
    """Gather droplet samples through a ramp (OLIC) or paint the ramp along each droplet's path (FROLIC)."""
    valid = np.isfinite(field)
    drops = (np.random.default_rng(seed).random(field.shape) < density) & valid
    if not drops.any():
        return np.where(valid, 0.0, np.nan)

    if cache is not None:
        paths = cache._paths(field, steps, step, drops if fast else None)
        if paths is not None:
            if fast:
                return paths.disks()
            return paths.trace(drops, np.arange(1, steps + 1, dtype=float), True)

    native = deps._native_symbol("lic_disks" if fast else "lic_trace")
    if native is not None:
        if fast:
            return native(field, drops, steps, step)
        return native(field, drops, np.arange(1, steps + 1, dtype=float), step, True)

    output = np.where(valid, 0.0, np.nan)
    sites = np.flatnonzero(drops if fast else valid)
    for start in range(0, sites.size, 32768):
        y, x = np.divmod(sites[start : start + 32768], field.shape[1])
        walk = _walk(field, x, y, steps, step)
        if fast:
            for offset, positions in walk:
                _disks(output, positions, (steps + 1 + offset) / (2 * steps + 1))
        else:
            # Gathering reverses the ramp sign. A pixel downstream of a
            # droplet sees the droplet at a negative streamline offset.
            total = np.zeros(x.shape)
            for offset, positions in walk:
                samples = _sample(drops, positions)
                total += (steps + 1 - offset) * np.where(np.isfinite(samples), samples, 0)
            # Zero extension at gaps avoids amplifying truncated streaks.
            output[y, x] = total / ((steps + 1) * (2 * steps + 1))
    return output
