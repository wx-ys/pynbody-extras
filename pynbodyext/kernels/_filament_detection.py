"""Digital thinning, normal-plane ridge localization and superlevel peak pairing."""

from collections import deque
from functools import lru_cache
from itertools import combinations, product
from typing import Any

import numpy as np
from pynbody.array import SimArray
from scipy.ndimage import gaussian_filter, minimum_filter

from pynbodyext.kernels.filaments import _prune, filament_graph


@lru_cache(maxsize=2)
def _offsets(d: int) -> np.ndarray:
    return np.array([x for x in product((-1, 0, 1), repeat=d) if any(x)], dtype=np.intp)


@lru_cache(maxsize=2)
def _neighbourhood(d: int) -> tuple[list[int], list[int], int, int, int]:
    """Bit sets for full foreground and face-connected background adjacency."""
    offsets = _offsets(d)
    delta = np.abs(offsets[:, None, :] - offsets[None, :, :])
    rank = np.sum(np.abs(offsets), axis=1)
    bits = 1 << np.arange(len(offsets))
    full = ((delta.max(axis=-1) == 1) @ bits).tolist()
    face = ((delta.sum(axis=-1) == 1) @ bits).tolist()
    return full, face, int((rank == 1) @ bits), int((rank <= 2) @ bits), int(bits.sum())


def _connected(sites: int, seeds: int, adj: list[int]) -> bool:
    """Check that all seeds belong to a single component through allowed sites."""
    if not seeds:
        return False
    pending = seeds & -seeds
    reached = pending
    while pending and seeds & ~reached:
        bit = pending & -pending
        new = adj[bit.bit_length() - 1] & sites & ~reached
        pending = (pending ^ bit) | new
        reached |= new
    return not (seeds & ~reached)


@lru_cache(maxsize=65536)
def _simple(d: int, code: int) -> bool:
    # Simple deletion under the dual (8,4) or (26,6) adjacency. Only
    # background components touching the centre by a face count. In 3-D
    # the corner sites are outside the background geodesic neighbourhood.
    if code.bit_count() <= 1:
        return False
    full, face, axial, near, all_sites = _neighbourhood(d)
    empty = all_sites ^ code
    return _connected(code, code, full) and _connected(empty & near, empty & axial, face)


def _neighbours(cells: np.ndarray, shape: tuple[int, ...], periodic: bool) -> np.ndarray:
    """Compressed adjacency on active cells with one shared exterior index."""
    n, d = cells.shape
    row = np.full(shape, n, dtype=np.int32)
    row[tuple(cells.T)] = np.arange(n, dtype=np.int32)
    halo = np.pad(row, 1, mode="wrap") if periodic else np.pad(row, 1, constant_values=n)
    stride = np.array(halo.strides) // halo.itemsize
    centers = (cells + 1) @ stride
    offsets = _offsets(d) @ stride
    near = np.empty((n, len(offsets)), dtype=np.int32)
    for start in range(0, n, 32768):
        end = start + 32768
        near[start:end] = halo.ravel()[centers[start:end, None] + offsets]
    return near


def _thin(cells: np.ndarray, near: np.ndarray, shape: tuple[int, ...], periodic: bool) -> np.ndarray:
    """Erode successive faces. Only non-neighbours can be removed together."""
    n, d = cells.shape
    dirs = np.flatnonzero(np.abs(_offsets(d)).sum(axis=1) == 1)
    dirs = np.column_stack([dirs[:d], dirs[::-1][:d]]).ravel()
    parity = cells % 2
    if periodic:
        odd = np.asarray(shape) % 2 == 1
        parity[(cells == np.asarray(shape) - 1) & odd] = 2
    color = parity @ (3 ** np.arange(d))
    alive = np.ones(n + 1, dtype=bool)
    alive[-1] = False
    bits = np.left_shift(np.int32(1), np.arange(near.shape[1], dtype=np.int32))
    ids = np.arange(n)
    while len(ids):
        before = len(ids)
        for direction in dirs:
            layer = ids[~alive[near[ids, direction]]]
            # Test in the current state, after earlier deletions in this layer.
            for group in np.unique(color[layer]):
                candidates = layer[color[layer] == group]
                codes = alive[near[candidates]] @ bits
                unique, inverse = np.unique(codes, return_inverse=True)
                simple = np.array([_simple(d, int(code)) for code in unique])
                alive[candidates[simple[inverse.reshape(-1)]]] = False
            ids = ids[alive[ids]]
        if before == len(ids):
            break
    return alive[:-1]


def _links(near: np.ndarray, keep: np.ndarray, d: int) -> np.ndarray:
    """Collapse independent local triangle boundaries, retaining larger cycles.

    The foreground graph joins touching pixel or voxel centres. Within one
    elementary cube the vertices of every triangle share a common point.
    Such a triangle bounds a filled face and does not represent a tunnel.
    Reduce face boundaries over the binary field, using longer lattice
    diagonals as pivots first. Each pivot replaces one edge by a path of
    lower-index edges, preserving connectivity. A winding triangle in a
    three-cell periodic direction does not lie in one elementary cube.
    """
    ids = np.flatnonzero(keep)
    adj = near[ids]
    rows, direction = np.nonzero(np.r_[keep, False][adj] & (ids[:, None] < adj))
    offsets = _offsets(d)
    rank = np.abs(offsets[direction]).sum(axis=1)
    order = np.lexsort((adj[rows, direction], ids[rows], rank))
    edges = np.column_stack((ids[rows], adj[rows, direction]))[order]
    forward: dict[int, dict[int, tuple[int, int]]] = {}
    for index, ((i, j), k) in enumerate(zip(edges.tolist(), direction[order].tolist(), strict=True)):
        forward.setdefault(i, {})[j] = (index, k)
    local = np.abs(offsets[:, None, :] - offsets[None, :, :]).max(axis=2) <= 1
    pivots: dict[int, set[int]] = {}
    for nbrs in forward.values():
        for j, (ij, dj) in nbrs.items():
            for k, (jk, _) in forward.get(j, {}).items():
                if k not in nbrs:
                    continue
                ik, dk = nbrs[k]
                if not local[dj, dk]:
                    continue
                cycle = {ij, jk, ik}
                while cycle:
                    pivot = max(cycle)
                    if pivot not in pivots:
                        pivots[pivot] = cycle
                        break
                    cycle ^= pivots[pivot]
    return np.delete(edges, list(pivots), axis=0)


def _thick(near: np.ndarray, ids: np.ndarray, d: int) -> np.ndarray:
    """Mark surviving complete 2-by-2 faces, a lower bound on unresolved sheets."""
    retained = np.zeros(len(near) + 1, dtype=bool)
    retained[ids] = True
    thick = np.zeros(len(near), dtype=bool)
    offsets = {tuple(v): i for i, v in enumerate(_offsets(d))}
    for a, b in combinations(np.eye(d, dtype=int), 2):
        directions = [offsets[tuple(v)] for v in (a, b, a + b)]
        face = near[np.ix_(ids, np.asarray(directions))]
        full = retained[face].all(axis=1)
        thick[ids[full]] = True
        thick[face[full]] = True
    return thick[ids]


def _boundary(
    valid: np.ndarray, cells: np.ndarray, scales: np.ndarray, step: np.ndarray, periodic: bool, ridge: bool
) -> np.ndarray:
    """Flag contact with missing data or the box over the full smoothing stencil."""
    flags = np.zeros(len(cells), dtype=bool)
    for sigma in np.unique(scales):
        margin = np.maximum(1, np.floor(4 * sigma / step + 0.5).astype(int) + int(ridge))
        selection = scales == sigma
        p = cells[selection]
        if valid.all():
            if not periodic:
                flags[selection] = ((p < margin) | (p + margin >= valid.shape)).any(axis=1)
        else:
            inside = minimum_filter(valid, size=tuple(2 * margin + 1), mode="wrap" if periodic else "constant", cval=0)
            flags[selection] = ~inside[tuple(p.T)]
    return flags


def _subtree(tree: list[list[int]], protected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(tree)
    # The minimal subtree containing all selected peaks represents this
    # filtration. The paths are not gradient integral curves.
    keep = np.ones(n, dtype=bool)
    degree = np.array([len(row) for row in tree])
    queue = deque(np.flatnonzero((degree <= 1) & ~protected).tolist())
    while queue:
        i = queue.popleft()
        keep[i] = False
        for j in tree[i]:
            if keep[j]:
                degree[j] -= 1
                if degree[j] == 1 and not protected[j]:
                    queue.append(j)
    links = np.array(
        [(i, j) for i in np.flatnonzero(keep) for j in tree[i] if i < j and keep[j]], dtype=np.intp
    ).reshape(-1, 2)
    return keep, links


def _basins(near: np.ndarray, rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connect each cell to its earliest neighbour and find the terminal peak."""
    n = len(near)
    earlier = np.empty(n, dtype=np.intp)
    for start in range(0, n, 32768):
        block = near[start : start + 32768]
        best = np.argmin(rank[block], axis=1)
        earlier[start : start + len(block)] = block[np.arange(len(block)), best]
    parent = np.where(rank[earlier] < rank[:n], earlier, np.arange(n))
    basin = parent
    while not np.array_equal(basin, basin[basin]):
        basin = basin[basin]
    return parent, basin


def _contacts(near: np.ndarray, rank: np.ndarray, basin: np.ndarray) -> np.ndarray:
    """Retain the earliest contact between each pair of ascending basins."""
    outer = np.r_[basin, len(basin)]
    contacts = []
    for start in range(0, len(near), 32768):
        block = near[start : start + 32768]
        stop = start + len(block)
        eligible = (rank[block] < rank[start:stop, None]) & (outer[block] != basin[start:stop, None])
        i, k = np.nonzero(eligible)
        if not len(i):
            continue
        j = block[i, k]
        contacts.append(np.column_stack((i + start, j)))
    if not contacts:
        return np.empty((0, 2), dtype=np.intp)
    pairs = np.concatenate(contacts)
    a, b = pairs.T
    lo = np.minimum(basin[a], basin[b])
    hi = np.maximum(basin[a], basin[b])
    order = np.lexsort((rank[b], rank[a], lo, hi))
    idx = order[np.r_[True, (np.diff(lo[order]) != 0) | (np.diff(hi[order]) != 0)]]
    return pairs[idx[np.lexsort((rank[b[idx]], rank[a[idx]]))]]


def _persistence(
    near: np.ndarray, values: np.ndarray, points: np.ndarray, cut: float, unit: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Pair superlevel peaks while descending through basin contacts only."""
    n = len(values)
    rank = np.empty(n + 1, dtype=np.intp)
    rank[-1] = n
    rank[np.argsort(-values, kind="stable")] = np.arange(n)
    parent, basin = _basins(near, rank)
    tree: list[list[int]] = [[] for _ in range(n)]
    for i, j in enumerate(parent.tolist()):
        if i != j:
            tree[i].append(j)
            tree[j].append(i)
    marks = np.full(n, "none", dtype="U7")
    protected = np.zeros(n, dtype=bool)
    records = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Upward paths visit only earlier cells. Hence contracting a basin
    # before processing contacts preserves every merge level. Equal heights
    # use the earlier flat index and generate no positive prominence.
    for i, j in _contacts(near, rank, basin).tolist():
        old, young = root(i), root(j)
        if old == young:
            continue
        if rank[old] > rank[young]:
            old, young = young, old
        drop = values[young] - values[i]
        if drop > 0:
            records.append((young, i, old))
            if drop >= cut:
                protected[young] = True
                marks[young] = "maximum"
                marks[i] = "saddle"
        parent[young] = old
        tree[i].append(j)
        tree[j].append(i)
    roots = parent == np.arange(n)
    protected[roots] = True
    marks[roots] = "maximum"
    keep, links = _subtree(tree, protected)
    p, s, t = np.array(records, dtype=np.intp).reshape(-1, 3).T
    delta = values[p] - values[s]
    pairs = {
        "peak": SimArray(points[p], "kpc"),
        "saddle": SimArray(points[s], "kpc"),
        "elder": SimArray(points[t], "kpc"),
        "persistence": SimArray(delta, unit),
        "peak_value": SimArray(values[p], unit),
        "saddle_value": SimArray(values[s], unit),
        "selected": delta >= cut,
    }
    return keep, links, marks, pairs


def _smooth(values: np.ndarray, valid: np.ndarray, sigma: np.ndarray, periodic: bool) -> np.ndarray:
    """Normalized convolution never creates observations in masked cells."""
    if not sigma.any():
        return values
    mode = "wrap" if periodic else "reflect"
    f = gaussian_filter(np.where(valid, values, 0.0), sigma, mode=mode)
    if not valid.all():
        weight = gaussian_filter(valid.astype(float), sigma, mode=mode)
        np.divide(f, weight, out=f, where=weight > 0)
        f[weight == 0] = np.nan
    return f


def _local_derivatives(x: np.ndarray, indices: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centred first and second differences at selected cells in physical units."""
    stride = np.array(x.strides) // x.itemsize
    d = len(step)
    center = (indices + 1) @ stride
    v = x.ravel()
    grad = np.empty((len(indices), d))
    hess = np.empty((len(indices), d, d))
    for a, i in enumerate(stride):
        l, r = v[center - i], v[center + i]
        grad[:, a] = (r - l) / (2 * step[a])
        hess[:, a, a] = ((l - v[center]) + (r - v[center])) / step[a] ** 2
        for b in range(a):
            j = stride[b]
            hess[:, a, b] = hess[:, b, a] = (
                (v[center + i + j] - v[center + i - j]) - (v[center - i + j] - v[center - i - j])
            ) / (4 * step[a] * step[b])
    return grad, hess


def _tensor_derivatives(stencil: np.ndarray, x: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the tensor quadratic and its first two derivatives by separable interpolation."""
    u = x / step
    value = np.stack((u * (u - 1) / 2, 1 - u**2, u * (u + 1) / 2), axis=-1)
    grad = np.stack((u - 0.5, -2 * u, u + 0.5), axis=-1) / step[:, None]
    hess = np.broadcast_to(np.array([1, -2, 1]) / step[:, None] ** 2, value.shape)
    basis = np.stack((value, grad, hess), axis=2)
    # Each output index 0, 1 or 2 denotes the derivative order in that coordinate.
    dim = len(step)
    f = stencil.reshape(len(x), -1, 3) @ basis[:, -1].transpose(0, 2, 1)
    f = basis[:, -2, None] @ f.reshape(len(x), -1, 3, 3)
    if dim == 3:
        f = basis[:, 0] @ f.reshape(len(x), 3, 9)
    derivatives = f.reshape(len(x), -1)
    first = 3 ** np.arange(dim - 1, -1, -1)
    return derivatives[:, first], derivatives[:, first[:, None] + first]


def _refine(
    halo: np.ndarray, cells: np.ndarray, step: np.ndarray, normal: np.ndarray, delta: np.ndarray, error: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Refine the transverse stationary point within the original measured stencil."""
    converged = np.zeros(len(delta), dtype=bool)
    rows = np.flatnonzero((np.abs(delta) <= step).all(axis=1))
    if not len(rows):
        return delta, converged
    stride = np.array(halo.strides) // halo.itemsize
    idx = (cells[rows] + 1) @ stride
    offsets = np.array(list(product((-1, 0, 1), repeat=len(step)))) @ stride
    stencil = halo.ravel()[idx[:, None] + offsets]
    # Remove a constant pedestal before evaluating small gradients.
    stencil -= halo.ravel()[idx, None]
    x = delta[rows]
    for _ in range(5):
        grad, hess = _tensor_derivatives(stencil, x, step)
        basis = normal[rows]
        projected = basis.transpose(0, 2, 1) @ grad[..., None]
        curvature = basis.transpose(0, 2, 1) @ hess @ basis
        valid = np.linalg.eigvalsh(curvature)[:, -1] < -error[rows]
        if not valid.any():
            break
        correction = np.zeros_like(x)
        correction[valid] = (basis[valid] @ np.linalg.solve(curvature[valid], projected[valid]))[..., 0]
        x = x - correction
        valid &= (np.abs(x) <= step).all(axis=1)
        done = valid & (np.abs(correction) <= 1e-11 * step).all(axis=1)
        # Commit only supported, converged maxima. The original Taylor
        # displacement remains available on all other rows.
        converged[rows[done]] = True
        delta[rows[done]] = x[done]
        move = valid & ~done
        if not move.any():
            break
        x, rows, stencil = x[move], rows[move], stencil[move]
    return delta, converged


def _ridge_candidates(
    halo: np.ndarray,
    cells: np.ndarray,
    step: np.ndarray,
    sigma: float,
    min_response: float,
    max_tangent_ratio: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a normal-plane maximum and intersect the local tangent with its voxel."""
    gradient, hessian = _local_derivatives(halo, cells, step)
    eig, basis = np.linalg.eigh(hessian)
    strength = -eig[:, -2] * sigma**2
    height = halo[tuple((cells + 1).T)]
    error = 64 * np.finfo(float).eps * (np.abs(height) / step.min() ** 2 + np.max(abs(eig), axis=1))
    good = (eig[:, -2] < -error) & (eig[:, -1] - eig[:, -2] > error) & (strength >= min_response)
    if max_tangent_ratio is not None:
        good &= abs(eig[:, -1]) <= -max_tangent_ratio * eig[:, -2]
    normal = basis[good, :, :-1]
    projected = np.einsum("nij,ni->nj", normal, gradient[good])
    delta = -np.einsum("nij,nj->ni", normal, projected / eig[good, :-1])
    delta, refined = _refine(halo, cells[good], step, normal, delta, error[good])
    # A circumscribed ball admits neighbouring parallel tracks and
    # erodes their ends during thinning. Intersect the actual cell.
    tangent = basis[good, :, -1]
    fixed = np.abs(tangent) < 1e-12
    divisor = np.where(fixed, 1.0, tangent)
    t1 = (-step / 2 - delta) / divisor
    t2 = (step / 2 - delta) / divisor
    lower = np.where(fixed, -np.inf, np.minimum(t1, t2)).max(axis=1)
    upper = np.where(fixed, np.inf, np.maximum(t1, t2)).min(axis=1)
    # Give a line exactly on a face to the cell on the positive side.
    aligned = (delta >= -step / 2 - 1e-12 * step) & (delta < step / 2 - 1e-12 * step)
    accept = (upper > lower) & np.all(~fixed | aligned, axis=1)
    take = np.flatnonzero(good)[accept]
    return take, strength[take], delta[accept], np.abs(eig[take, -1] / eig[take, -2]), refined[accept]


def _ridges(
    data: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    step: np.ndarray,
    scales: tuple[float, ...],
    periodic: bool,
    min_response: float,
    max_tangent_ratio: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Retain only sparse candidates across scales, with bounded eigenproblem batches."""
    indices = [np.empty(0, dtype=np.intp)]
    attributes = [np.empty((0, 5 + data.ndim))]
    for sigma in scales:
        field = _smooth(data, valid, sigma / step, periodic)
        halo = np.ascontiguousarray(np.pad(field, 1, mode="wrap" if periodic else "symmetric"))
        support = valid & (field >= threshold)
        # Every derivative and tensor fit uses the same local stencil.
        # A filter narrower than a pixel can leave entire neighbours unobserved.
        finite = np.isfinite(field)
        if not finite.all():
            support &= minimum_filter(finite, size=3, mode="wrap" if periodic else "reflect")
        seeds = np.flatnonzero(support)
        for start in range(0, len(seeds), 32768):
            rows = seeds[start : start + 32768]
            sites = np.column_stack(np.unravel_index(rows, data.shape))
            keep, score, delta, ratio, refined = _ridge_candidates(
                halo, sites, step, sigma, min_response, max_tangent_ratio
            )
            target = rows[keep]
            indices.append(target)
            attributes.append(
                np.column_stack((score, np.full(len(keep), sigma), field.ravel()[target], ratio, refined, delta))
            )
    all_rows = np.concatenate(indices)
    features = np.concatenate(attributes)
    # Ascending scale breaks ties in strength. Reorder by flat cell ID.
    order = np.lexsort((features[:, 1], -features[:, 0], all_rows))
    selected = np.unique(all_rows[order], return_index=True)[1]
    winners = order[selected]
    return np.column_stack(np.unravel_index(all_rows[winners], data.shape)), features[winners]


def _extract(
    data: np.ndarray,
    axes: tuple[str, ...],
    origin: np.ndarray,
    step: np.ndarray,
    unit: Any,
    *,
    method: str,
    threshold: float,
    scales: tuple[float, ...],
    min_length: float,
    periodic: bool,
    persistence: float,
    min_response: float,
    max_tangent_ratio: float | None,
) -> dict[str, Any]:
    valid = np.isfinite(data)
    if periodic and min(data.shape) < 3:
        raise ValueError("Periodic extraction requires at least three cells per axis.")
    box = step * np.array(data.shape) if periodic else None
    d = data.ndim
    extra: dict[str, Any] = {}
    if method == "ridge":
        cells, attrs = _ridges(data, valid, threshold, step, scales, periodic, min_response, max_tangent_ratio)
        points = origin + (cells + 0.5) * step + attrs[:, 5:]
        response, scale, values, ratio = attrs[:, :4].T
    else:
        field = _smooth(data, valid, scales[0] / step, periodic)
        foreground = valid & (field >= threshold)
        if method == "geometric" and periodic and foreground.all():
            raise ValueError("Thinning a periodic mask requires an exterior. Raise the threshold or restrict the mask.")
        cells = np.argwhere(foreground)
        points = origin + (cells + 0.5) * step
        values = field[tuple(cells.T)]
        scale = np.full(len(cells), scales[0])
        response = np.full(len(cells), np.nan)
    near = _neighbours(cells, data.shape, periodic)
    if method == "persistence":
        keep, links, critical, extra["pairs"] = _persistence(near, values, points, persistence, unit)
    else:
        keep = _thin(cells, near, data.shape, periodic)
        links = _links(near, keep, d)
        critical = np.full(len(cells), "none", dtype="U7")
    ids = np.flatnonzero(keep)
    selected, links = _prune(points[keep], (np.cumsum(keep) - 1)[links], box, min_length)
    ids = ids[selected]
    graph = filament_graph(points[ids], links, axes=axes, boxsize=box, critical=critical[ids])
    # Distinguish a measured zero from a boundary or unsupported field.
    if method == "ridge":
        extra.update(tangent_ratio=ratio[ids], max_tangent_ratio=max_tangent_ratio, refined=attrs[ids, 4].astype(bool))
    graph.update(extra)
    graph.update(
        method=method,
        threshold=SimArray(threshold, unit),
        scales=SimArray(scales, "kpc"),
        min_length=SimArray(min_length, "kpc"),
        persistence=SimArray(persistence, unit),
        min_response=SimArray(min_response, unit),
        origin=SimArray(origin, "kpc"),
        step=SimArray(step, "kpc"),
        shape=data.shape,
        cell=cells[ids],
        height=SimArray(values[ids], unit),
        undersampled=(scale[ids] > 0) & (scale[ids] < step.max()),
        thick=_thick(near, ids, d),
        boundary=_boundary(valid, cells[ids], scale[ids], step, periodic, method == "ridge"),
        scale=SimArray(scale[ids], "kpc"),
        response=SimArray(response[ids], unit),
        masked_cells=int((~valid).sum()),
    )
    return graph
