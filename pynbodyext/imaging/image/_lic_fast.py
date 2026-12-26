"""Reuse long streamlines and sliding convolutions for planar Fast LIC.

Stalling & Hege (1995), doi:10.1145/218380.218448, sections 3 and 5.
Here the integrator and boundary rules are shared with the centre-seeded
method. Sampling away from pixel centres makes this a distinct estimator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.util import deps

from ._lic_core import _direction, _sample

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._lic_cache import LICCache


def _paths(field: np.ndarray, indices: np.ndarray, radius: int, step: float) -> np.ndarray:
    """Trace both arms in parallel. Rows advance along paths, columns index seeds."""
    y, x = np.divmod(indices, field.shape[1])
    paths = np.full((2 * radius + 1, indices.size), np.nan, dtype=complex)
    paths[radius] = x + 1j * y
    tangent = _direction(field[y, x])
    # Pick the same traversal order even when the entire field is reversed.
    reverse = (tangent.real < 0) | ((tangent.real == 0) & (tangent.imag < 0))
    delta = np.where(reverse, -step, step)
    delta = np.concatenate((-delta, delta))
    pos = np.tile(paths[radius], 2)
    tangent = np.tile(tangent, 2)
    for i in range(1, radius + 1):
        mid = pos + 0.5 * delta * tangent
        pos = pos + delta * _direction(_sample(field, mid))
        tangent = _direction(_sample(field, pos))
        alive = np.isfinite(tangent)
        if not alive.any():
            break
        pos[~alive] = np.nan
        paths[radius - i], paths[radius + i] = pos.reshape(2, -1)
    return paths


def _moving_sum(values: np.ndarray, width: int) -> np.ndarray:
    """Add entering samples and subtract departing samples via prefix differences."""
    prefix = np.cumsum(values, axis=0, dtype=float)
    sums = prefix[width - 1 :].copy()
    sums[1:] -= prefix[:-width]
    return sums


def _convolve(samples: np.ndarray, steps: int, kernel: str) -> np.ndarray:
    """Evaluate all full windows, renormalizing wherever either arm terminated."""
    valid = np.isfinite(samples)
    samples[~valid] = 0
    width = 2 * steps + 1
    mass = _moving_sum(valid, width)
    total = _moving_sum(samples, width)
    if kernel == "hann":
        # cos(a-b) = cos(a)cos(b) + sin(a)sin(b). Two more sliding
        # sums give the cosine taper, including at truncated windows.
        phase = np.arange(samples.shape[0])[:, None] * (np.pi / (steps + 1))
        for basis in (np.cos(phase), np.sin(phase)):
            centre = basis[steps:-steps]
            total += centre * _moving_sum(samples * basis, width)
            mass += centre * _moving_sum(valid * basis, width)
    return np.divide(total, mass, out=np.zeros_like(total), where=mass > 0)


def _seed_batches(field: np.ndarray, weights: np.ndarray, steps: int) -> Iterator[tuple[np.ndarray, int]]:
    """Choose seeds only where the previous batches have left no hits."""
    # Avoid scanline bias. Use a separate, fixed sequence for seed order so
    # the caller's noise realization never changes the streamline sampling.
    seeds = np.flatnonzero(np.isfinite(field))
    np.random.default_rng(0).shuffle(seeds)
    # Keep a halo of 'steps' samples at either end of every emitted segment.
    # Limit temporary path storage independently of detector size.
    reach = min(64, max(8, 2 * steps))
    batch = min(max(64, seeds.size // reach), max(1, 262144 // (steps + reach)))
    # Bound the candidate list to avoid repeatedly scanning a whole large detector.
    block = 128 * batch
    for start in range(0, seeds.size, block):
        candidates = seeds[start : start + block]
        short = candidates.size // 100
        while candidates.size:
            pending = candidates[weights[candidates] == 0]
            if not pending.size:
                break
            # Once the block is 99% covered, trace only at the missing centres.
            yield pending[:batch], 0 if pending.size <= short else reach
            candidates = pending[batch:]


def _numpy_batch(
    field: np.ndarray, noise: np.ndarray, indices: np.ndarray, span: int, steps: int, step: float, kernel: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the flattened stream of pixel contributions in sample-major order."""
    paths = _paths(field, indices, span + steps, step)
    samples = _sample(noise, paths)
    means = _convolve(samples, steps, kernel)
    centres = paths[steps:-steps]
    valid = np.isfinite(centres)
    points = centres[valid]
    x, y = np.rint(points.real), np.rint(points.imag)
    hits = y.astype(np.intp) * field.shape[1] + x.astype(np.intp)
    # Prefer traces close to a pixel centre over grazing hits.
    weight = (1 - np.abs(points.real - x)) * (1 - np.abs(points.imag - y))
    return hits, means[valid] * weight, weight


def fast_lic(
    field: np.ndarray, noise: np.ndarray, steps: int, step: float, kernel: str, *, cache: LICCache | None = None
) -> np.ndarray:
    """Accumulate filtered hits and seed any remaining holes on the prepared field."""
    plan, budget = (None, 0) if cache is None else cache._lookup("fast", field, steps, step)
    if plan is not None:
        return plan.render(noise, kernel)
    whole = deps._native_symbol("lic_fast")
    if whole is not None and steps <= 262144 - 64:
        # Only the random inputs come from NumPy. Native code maps random
        # ranks to valid detector pixels and schedules all trajectory batches.
        ranks = np.random.default_rng(0).permutation(np.count_nonzero(np.isfinite(field)))
        pixels, plan = whole(field, noise, steps, step, kernel, ranks, budget)
        if cache is not None and plan is not None:
            cache._retain(plan, "fast", field, steps, step)
        return pixels

    # Older extensions may support just the convolution of a single batch.
    output = np.zeros(field.size)
    weights = np.zeros(field.size)
    native = deps._native_symbol("lic_fast_batch")
    for indices, span in _seed_batches(field, weights, steps):
        batch = native if native is not None and steps + span <= 262144 else _numpy_batch
        hits, contributions, weight = batch(field, noise, indices, span, steps, step, kernel)
        np.add.at(output, hits, contributions)
        np.add.at(weights, hits, weight)
    result = np.divide(output, weights, out=np.full_like(output, np.nan), where=weights > 0)
    return result.reshape(field.shape)
