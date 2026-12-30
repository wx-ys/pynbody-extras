"""Conservative assignment and interpolation on regular grids and particle supports."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.util.arrays import array_unit_source, lengths_in_kpc as _lengths

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


_Pairs = Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]
_BATCH = 131072


def grid_slices(size: int, *, batch: int = _BATCH) -> Iterator[slice]:
    """Yield consecutive particle rows for grid assignment or interpolation.

    The stop of the last slice is the input length, so arrays of
    original row numbers and the sliced data always have equal length.

    Examples
    --------
    >>> from pynbodyext.kernels.grids import grid_slices
    >>> assert list(grid_slices(5, batch=3)) == [slice(0, 3), slice(3, 5)]
    """
    if size < 0 or batch < 1:
        raise ValueError("Grid size must be nonnegative and batch size must be positive.")
    for start in range(0, size, batch):
        yield slice(start, min(start + batch, size))


def real_fft_wavenumbers(
    shape: tuple[int, ...], steps: np.ndarray, axes: tuple[str, ...]
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return sparse angular wavevectors and odd-derivative symbols in xyz order.

    Shape, cell widths and axis names follow the array dimensions. The
    final dimension uses the real FFT half spectrum. Keep k² at Nyquist
    for diagonal curvature and set the corresponding odd factor to zero.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.kernels.grids import real_fft_wavenumbers
    >>> k, odd = real_fft_wavenumbers((8, 6, 4), np.ones(3), ("z", "y", "x"))
    >>> assert k[0].shape == (1, 1, 3)
    >>> assert k[0][0, 0, 2] == np.pi and odd[0][0, 0, 2] == 0
    """
    if len(shape) != 3 or len(axes) != 3 or set(axes) != {"x", "y", "z"} or min(shape) < 1:
        raise ValueError("Require three positive grid dimensions and a permutation of x, y, z.")
    steps = np.asanyarray(steps)
    if (
        steps.shape != (3,)
        or steps.dtype.kind not in "iuf"
        or np.ma.is_masked(steps)
        or not np.all(np.isfinite(steps) & (steps > 0))
    ):
        raise ValueError("Require three finite positive grid spacings.")
    freq = [2 * np.pi * np.fft.fftfreq(n, d=dx) for n, dx in zip(shape, steps, strict=True)]
    freq[-1] = 2 * np.pi * np.fft.rfftfreq(shape[-1], d=steps[-1])
    wave = np.ix_(*(k.copy() for k in freq))
    # The +/- Nyquist samples coincide. Average the two signs independently
    # for each axis. An odd power vanishes, but the diagonal k_i² survives.
    for k, n in zip(freq, shape, strict=True):
        if n % 2 == 0:
            k[n // 2] = 0
    odd = np.ix_(*freq)
    order = [axes.index(name) for name in "xyz"]
    return tuple(wave[i] for i in order), tuple(odd[i] for i in order)


def _corners(
    points: np.ndarray, edges: tuple[np.ndarray, ...], method: str, periodic: bool, *, batch: int = _BATCH
) -> Iterator[tuple[np.ndarray, tuple[np.ndarray, ...], np.ndarray]]:
    """Adjoint weights for deposition and sampling, coordinates already in bounds."""
    if method not in ("ngp", "cic"):
        raise ValueError("Grid method must be 'ngp' or 'cic'.")
    for block in grid_slices(len(points), batch=batch):
        rows = np.arange(block.start, block.stop)
        choices: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
        for coord, edge in zip(points[block].T, edges, strict=True):
            size = len(edge) - 1
            if method == "ngp" or size == 1:
                index = np.clip(np.searchsorted(edge, coord, side="right") - 1, 0, size - 1)
                choices.append(((index, np.ones(len(rows))),))
                continue
            centre = (edge[:-1] + edge[1:]) / 2
            length = edge[-1] - edge[0]
            extended = np.r_[centre[-1] - length, centre, centre[0] + length]
            i = np.searchsorted(extended, coord, side="right") - 1
            frac = (coord - extended[i]) / (extended[i + 1] - extended[i])
            if not periodic:
                frac = np.where(i == 0, 1.0, np.where(i == size, 0.0, frac))
            choices.append((((i - 1) % size, 1 - frac), (i % size, frac)))
        for corner in product(*choices):
            vertices, coefficients = zip(*corner, strict=True)
            weights = coefficients[0]
            for coefficient in coefficients[1:]:
                weights = weights * coefficient
            use = weights > 0
            if use.all():
                yield rows, vertices, weights
            elif use.any():
                yield rows[use], tuple(axis[use] for axis in vertices), weights[use]


def _stencil(
    points: np.ndarray, edges: tuple[np.ndarray, ...], method: str, periodic: bool, *, batch: int = _BATCH
) -> _Pairs:
    """Flatten only for depositors accumulating into one-dimensional buffers."""
    shape = tuple(len(edge) - 1 for edge in edges)
    for rows, vertices, weights in _corners(points, edges, method, periodic, batch=batch):
        yield rows, np.asarray(np.ravel_multi_index(vertices, shape)), weights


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
    with np.errstate(over="ignore"):
        position = (distance / smoothing) ** 2 / 4.0 * len(samples)
    inside = position < len(samples)
    index = np.where(inside, position, 0).astype(np.intp)
    table = samples[index]
    return np.where(inside, table, 0.0) / smoothing ** int(getattr(kernel, "h_power", 3))


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any, *, batch: int = _BATCH) -> _Pairs:
    """Find complete particle supports, bounding the number of live neighbour pairs."""
    from pynbody.sph.kernels import CubicSplineKernel
    from scipy.spatial import cKDTree

    if not len(pos) or not len(targets):
        return
    if box is not None:
        pos = (pos % box) % box
        targets = (targets % box) % box
    tree = cKDTree(targets, boxsize=box)
    counts = tree.query_ball_point(pos, 2 * h, return_length=True)
    active = np.flatnonzero(counts)
    sizes = counts[active]
    cumulative = np.cumsum(sizes)
    kernel = CubicSplineKernel()
    projected = kernel.projection() if pos.shape[1] == 2 else None
    first = 0
    while first < len(active):
        limit = cumulative[first] - sizes[first] + batch
        last = max(first + 1, int(np.searchsorted(cumulative, limit, side="right")))
        source = active[first:last]
        row = np.repeat(source, sizes[first:last])
        dest = np.concatenate(tree.query_ball_point(pos[source], 2 * h[source])).astype(np.intp, copy=False)
        delta = minimum_image(pos[row] - targets[dest], box)
        d = np.linalg.norm(delta, axis=1)
        if projected is None:
            w = kernel.value(d / h[row], 1.0) / h[row] ** 3
        else:
            w = kernel_weights(d, h[row], projected)
        keep = w > 0
        yield row[keep], dest[keep], w[keep]
        first = last


def _scale(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return values * weight.reshape((-1,) + (1,) * (values.ndim - 1))


def _accumulate(
    values: np.ndarray,
    pairs: _Pairs,
    n: int,
    weights: np.ndarray | None,
    *,
    initial: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    total, norm = initial if initial is not None else (np.zeros((n, *values.shape[1:])), np.zeros(n))
    for row, cell, fraction in pairs:
        factor = fraction if weights is None else fraction * weights[row]
        np.add.at(total, cell, _scale(values[row], factor))
        np.add.at(norm, cell, factor)
    if not np.isfinite(total).all() or not np.isfinite(norm).all():
        raise ValueError("Field sums must be finite.")
    return total, norm


def _mean(total: np.ndarray, norm: np.ndarray) -> np.ndarray:
    den = norm.reshape((-1,) + (1,) * (total.ndim - 1))
    return np.divide(total, den, out=np.full_like(total, np.nan), where=den > 0)


def _normalize_psf(psf: ArrayLike) -> np.ndarray:
    """Normalize a two-dimensional point spread function by its integral."""
    array = np.asarray(psf, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"psf must be a 2-D kernel, got shape {array.shape}.")
    total = array.sum()
    if not np.isfinite(total) or total == 0.0:
        raise ValueError(f"psf sums to {total}, cannot normalize a zero-sum kernel.")
    return array / total


def _points(points: Any, dim: int) -> np.ndarray:
    xyz = _lengths(points)
    if xyz.shape[-1:] != (dim,):
        raise ValueError(f"points must have a last dimension of length {dim}.")
    return xyz


def sample_grid(result: Mapping[str, Any], points: Any, field: str = "values", *, method: str = "cic") -> SimArray:
    """Sample a deposited field, projected map or stack of spectral channels.

    Parameters
    ----------
    result : mapping
        Deposited values and bin edges, with optional periodicity.
    points : array-like
        Sample coordinates in kpc with spatial dimensions last, in bin order.
    field : str, default "values"
        Name of a measured array on the input grid.
    method : {"cic", "ngp"}
        Interpolate linearly (default) or take the containing cell.

    Returns
    -------
    SimArray
        Field samples in original units, preserving vector or channel dimensions.

    See Also
    --------
    GridSample : Attach interpolation to a measurement graph.

    Notes
    -----
    Points have shape (..., ndim) in bin order in kpc or convertible units.
    Trailing field dimensions survive sampling. Use method='ngp' for cell
    ownership or 'cic' for multilinear interpolation. Positions outside a
    nonperiodic grid and positive-weight contributions from missing cells
    return NaN. A grid's periodic flag wraps coordinates before sampling.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The values field is 1 K everywhere.

    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import sample_grid
    >>> axis = SimArray([0.0, 1.0, 2.0], "kpc")
    >>> grid = {"edges": (axis,) * 3, "values": SimArray(np.ones((2, 2, 2)), "K")}
    >>> out = sample_grid(grid, [[1, 1, 1]])
    >>> np.testing.assert_allclose(out.in_units("K"), [1])
    """
    bounds = result.get("edges", tuple(result[k] for k in ("x_edges", "y_edges", "z_edges") if k in result))
    include = result.get("include_rightmost", (True,) * len(bounds))
    axes = result.get("axes", ())
    # Stored PPV data carry the channel axis alongside both spatial axes.
    if len(bounds) == 3 and len(axes) == 3 and axes[-1] == "velocity":
        bounds, include = bounds[:2], include[:2]
    edges = tuple(_lengths(x) for x in bounds)
    if not 1 <= len(edges) <= 3 or any(e.ndim != 1 or len(e) < 2 or np.any(np.diff(e) <= 0) for e in edges):
        raise ValueError("Supply one to three strictly increasing grid axes.")
    data = result[field]
    raw = np.asarray(data)
    dim = len(edges)
    if raw.shape[:dim] != tuple(len(e) - 1 for e in edges) or raw.dtype.kind not in "iuf":
        raise ValueError("Field shape must match the spatial grid.")
    source = array_unit_source(data)
    mask = np.ma.getmask(data)
    xyz = _points(points, dim)
    q = xyz.reshape(-1, dim).copy()
    periodic = result.get("periodic", False)
    inside = np.ones(len(q), dtype=bool)
    for coord, edge, right in zip(q.T, edges, include, strict=True):
        if periodic:
            coord[:] = (coord - edge[0]) % (edge[-1] - edge[0]) + edge[0]
        else:
            inside &= (coord >= edge[0]) & ((coord <= edge[-1]) if right else (coord < edge[-1]))
    tail = raw.shape[dim:]
    # A strided image or masked volume may be much larger than the
    # query. Gather the positive-weight corners before applying masks.
    out = np.zeros((len(q), *tail))
    selected = None if inside.all() else np.flatnonzero(inside)
    if selected is not None:
        out[~inside] = np.nan
        q = q[selected]
    for local, corners, fraction in _corners(q, edges, method, periodic, batch=_BATCH):
        values = raw[corners]
        if mask is not np.ma.nomask:
            values = np.where(mask[corners], np.nan, values)
        row = local if selected is None else selected[local]
        # Rows are strictly increasing. A contiguous run can update a
        # view without copying the full batch for indexed assignment.
        dest = slice(row[0], row[-1] + 1) if row[-1] - row[0] + 1 == len(row) else row
        out[dest] += _scale(values, fraction)
    return SimArray(out.reshape(xyz.shape[:-1] + tail), source.units if units.has_unit(source) else "1")
