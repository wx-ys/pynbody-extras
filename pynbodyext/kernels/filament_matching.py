"""Arc-length weighted, bidirectional comparisons of spatial filament tracers."""

from collections.abc import Iterator
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.filaments import _box, _branch, _delta, _Graph, _length, _project, _Segments, _tie_radius
from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units

__all__ = ["match_filaments"]


_PAIR_BATCH = 65536
_ROUNDOFF = 64 * np.finfo(float).eps


def _probe_neighbours(b: _Segments, points: np.ndarray, tol: float) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Bound candidate projections per batch, keeping each probe and its competitors together."""
    q = b.wrap(points)
    radius = tol + b.bound
    cumulative = None
    if len(q) * len(b.v) > _PAIR_BATCH:
        sizes = b.tree.query_ball_point(q, radius, return_length=True)
        cumulative = np.r_[0, np.cumsum(sizes)]
    start = 0
    while start < len(q):
        end = len(q)
        if cumulative is not None:
            limit = cumulative[start] + _PAIR_BATCH
            end = max(start + 1, int(np.searchsorted(cumulative, limit, side="right")) - 1)
        hits = b.tree.query_ball_point(q[start:end], radius)
        ix = np.concatenate(hits).astype(np.intp)
        if len(ix):
            yield np.repeat(np.arange(start, end), [len(h) for h in hits]), ix
        start = end


def _starts(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Group adjacent equal pairs of integer IDs."""
    return np.r_[0, 1 + np.flatnonzero((np.diff(left) != 0) | (np.diff(right) != 0))]


def _directed(
    a: _Segments, b: _Segments, lengths: np.ndarray, tol: float, step: float
) -> dict[tuple[int, int], np.ndarray]:
    """Accumulate one nearest projection per probe per candidate target branch."""
    stats: dict[tuple[int, int], np.ndarray] = {}
    if not len(a.v) or not len(b.v):
        return stats
    count = np.maximum(1, np.ceil(a.length / step).astype(np.intp))
    totals = np.bincount(a.owner, weights=count)
    stop = np.cumsum(count)
    ds = a.length / count
    start = stop - count
    for lo in range(0, int(stop[-1]), 2048):
        index = np.arange(lo, min(lo + 2048, stop[-1]))
        segment = np.searchsorted(stop, index, side="right")
        frac = (index - start[segment] + 0.5) / count[segment]
        p = a.a[segment] + frac[:, None] * a.v[segment]
        for row, ix in _probe_neighbours(b, p, tol):
            dist, off, _ = _project(p[row] - b.mid[ix], b.v[ix], b.box)
            valid = np.flatnonzero(dist <= tol)
            if not len(valid):
                continue
            # Projecting onto a bend can tie the two incident links. Use
            # the earlier segment in traversal order, as in filament_distance.
            order = valid[np.lexsort((ix[valid], b.owner[ix[valid]], row[valid]))]
            starts = _starts(row[order], b.owner[ix[order]])
            closest = np.minimum.reduceat(dist[order], starts)
            limit = np.repeat(_tie_radius(closest), np.diff(np.r_[starts, len(order)]))
            first = np.where(dist[order] <= limit, np.arange(len(order)), len(order))
            choice = order[np.minimum.reduceat(first, starts)]
            i, j = segment[row[choice]], ix[choice]
            cosine = np.sum(a.v[i] * b.v[j], axis=1) / (a.length[i] * b.length[j])
            values = ds[i, None] * np.column_stack(
                (np.ones(len(i)), dist[choice], cosine, np.abs(cosine), -off[choice])
            )
            left, right = a.owner[i], b.owner[j]
            permutation = np.lexsort((right, left))
            head = _starts(left[permutation], right[permutation])
            keys = np.column_stack((left, right))[permutation[head]]
            sums = np.add.reduceat(np.ascontiguousarray(values[permutation].T), head, axis=1).T
            records = np.column_stack((sums, np.diff(np.r_[head, len(i)])))
            for key, record in zip(keys.tolist(), records, strict=True):
                pair = (key[0], key[1])
                if pair in stats:
                    stats[pair] += record
                else:
                    stats[pair] = record.copy()
    # Full probe coverage is exact even if repeated additions of ds drift.
    # Use arc weights for incomplete coverage.
    for (branch, _), record in stats.items():
        record[-1] = 1.0 if record[-1] == totals[branch] else min(1.0, record[0] / lengths[branch])
    return stats


def _preferred(owner: np.ndarray, n: int, eligible: np.ndarray, score: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Rank coverage then distance. In either direction the sorted pairs put lower IDs first."""
    rows = np.flatnonzero(eligible)
    highest = np.zeros(n)
    np.maximum.at(highest, owner[rows], score[rows])
    rows = rows[score[rows] >= highest[owner[rows]] - _ROUNDOFF]
    closest = np.full(n, np.inf)
    np.minimum.at(closest, owner[rows], distance[rows])
    best = closest[owner[rows]]
    rows = rows[distance[rows] <= _tie_radius(best)]
    result = np.full(n, len(owner), dtype=np.intp)
    np.minimum.at(result, owner[rows], rows)
    result[result == len(owner)] = -1
    return result


def _triplets(g: _Graph) -> np.ndarray:
    """Positions of two terminal maxima and exactly one interior saddle, when labelled."""
    vertices = lengths_in_kpc(g["vertices"])
    triplets = np.full((len(g["length"]), 3, vertices.shape[1]), np.nan)
    for branch in np.flatnonzero(~g["closed"]):
        ids = _branch(g, branch)
        labels = g["critical"][ids]
        if labels[0] != "maximum" or labels[-1] != "maximum" or np.count_nonzero(labels == "maximum") != 2:
            continue
        saddle = ids[labels == "saddle"]
        if len(saddle) == 1:
            triplets[branch] = vertices[[ids[0], ids[-1], saddle[0]]]
    return triplets


def _correspondence(
    a: _Graph, b: _Graph, x: np.ndarray, y: np.ndarray, reversed_: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose the endpoint ordering with the smaller maximum node distance."""
    left, right = _triplets(a)[x], _triplets(b)[y]
    box = _box(a)
    direct = np.linalg.norm(_delta(left - right, box), axis=2)
    swapped = np.linalg.norm(_delta(left[:, :2] - right[:, 1::-1], box), axis=2)
    first = direct[:, :2].max(axis=1)
    second = swapped.max(axis=1)
    reverse = np.where(first == second, reversed_, second < first)
    return np.where(reverse[:, None], swapped, direct[:, :2]), direct[:, 2], reverse


def _match_settings(
    tolerance: Any, spacing: Any, min_coverage: float, min_alignment: float, landmark_tolerance: Any
) -> tuple[float, float, float, float, float | None]:
    tol = _length(tolerance, "tolerance")
    step = tol / 2 if spacing is None else _length(spacing, "spacing")
    coverage_cut = scalar_in_units(min_coverage, "1", "min_coverage")
    angle_cut = scalar_in_units(min_alignment, "1", "min_alignment")
    if not 0 <= coverage_cut <= 1 or not 0 <= angle_cut <= 1:
        raise ValueError("min_coverage and min_alignment must be in [0, 1].")
    landmark = None if landmark_tolerance is None else _length(landmark_tolerance, "landmark_tolerance")
    return tol, step, coverage_cut, angle_cut, landmark


def match_filaments(
    reference: _Graph,
    target: _Graph,
    tolerance: Any,
    *,
    spacing: Any = None,
    min_coverage: float = 0.5,
    min_alignment: float = 0.5,
    landmark_tolerance: Any = None,
) -> dict[str, Any]:
    """Compare tracer networks by bidirectional arc coverage and local tangent alignment.

    Parameters
    ----------
    reference, target : mapping
        Graphs in one physical frame with matching axes and periodicity.
    tolerance : length
        Maximum distance to a candidate segment in kpc, strictly positive.
    spacing : length, optional
        Maximum probe spacing in kpc, default half the tolerance.
    min_coverage : float, default 0.5
        Required fraction in each direction, between zero and one.
    min_alignment : float, default 0.5
        Minimum mean absolute tangent cosine, between zero and one.
    landmark_tolerance : length, optional
        Also require both terminal maxima and one interior saddle to
        agree within this distance in kpc. Missing or extra labels fail.

    Returns
    -------
    dict
        Per reference branch, match (-1 for none), candidate_count, mutual,
        reversed, coverage (forward, backward), alignment, distance and
        mean target-minus-reference offset in kpc. The pairs table records
        every candidate with support in both directions, including rejected ones.
        The optional landmark cut adds node_distance in reference order
        and saddle_distance, in kpc.

    See Also
    --------
    filament_distance : Inspect individual projected offsets.
    filament_frame : Orient a matched branch for profile comparison.

    Notes
    -----
    Probe the midpoint of each equal subdivision of a link. Accumulate
    arc-length weighted statistics on the portions within tolerance. Rank
    by the lesser coverage, then smaller mean distance, then branch ID.
    Mutual means each side ranks the other first. A split can produce
    several candidates. Reversal uses the signed tangent cosine or, with
    the landmark cut, the endpoint order minimizing the larger node
    separation. It has no dynamical meaning. Offsets may cancel. Check the
    mean scalar distance as well. A match alone cannot measure a pattern speed.

    Examples
    --------
    >>> from pynbodyext.properties import filament_graph, match_filaments
    >>> a = filament_graph([[0, 0], [3, 0]], [[0, 1]])
    >>> b = filament_graph([[3, 1], [0, 1]], [[0, 1]])
    >>> q = match_filaments(a, b, 1.5)
    >>> assert q["mutual"][0] and q["reversed"][0]
    """
    tol, step, coverage_cut, angle_cut, landmark = _match_settings(
        tolerance, spacing, min_coverage, min_alignment, landmark_tolerance
    )
    if (
        tuple(reference["axes"]) != tuple(target["axes"])
        or reference["periodic"] != target["periodic"]
        or (
            reference["periodic"]
            and not np.allclose(
                lengths_in_kpc(reference["boxsize"]), lengths_in_kpc(target["boxsize"]), rtol=1e-12, atol=0
            )
        )
    ):
        raise ValueError("Use matching spatial axes and periodic domains.")
    a, b = _Segments(reference), _Segments(target)
    lc = lengths_in_kpc(reference["length"])
    rc = lengths_in_kpc(target["length"])
    forward = _directed(a, b, lc, tol, step)
    backward = _directed(b, a, rc, tol, step)
    keys = sorted((i, j) for i, j in forward if (j, i) in backward)
    x, y = np.array(keys, dtype=np.intp).reshape(-1, 2).T
    f = np.array([forward[key] for key in keys]).reshape(-1, 5 + a.d)
    r = np.array([backward[j, i] for i, j in keys]).reshape(-1, 5 + a.d)
    coverage = np.column_stack((f[:, -1], r[:, -1]))
    weights = f[:, 0] + r[:, 0]
    distance = (f[:, 1] + r[:, 1]) / weights
    alignment = np.clip((f[:, 3] + r[:, 3]) / weights, 0, 1)
    reversed_ = (f[:, 2] + r[:, 2]) < 0
    offset = (f[:, 4:-1] - r[:, 4:-1]) / weights[:, None]
    score = coverage.min(axis=1)
    eligible = (score >= coverage_cut - _ROUNDOFF) & (alignment >= angle_cut - _ROUNDOFF)
    landmarks = {}
    if landmark is not None:
        nodes, saddle, reversed_ = _correspondence(reference, target, x, y, reversed_)
        eligible &= (nodes <= landmark).all(axis=1) & (saddle <= landmark)
        landmarks = {"node_distance": SimArray(nodes, "kpc"), "saddle_distance": SimArray(saddle, "kpc")}
    chosen = _preferred(x, len(lc), eligible, score, distance)
    opposite = _preferred(y, len(rc), eligible, score, distance)
    forward_match = np.full(len(lc), -1, dtype=np.intp)
    found = chosen >= 0
    forward_match[found] = y[chosen[found]]
    rows = np.arange(len(x))
    mutual = (chosen[x] == rows) & (opposite[y] == rows)
    detail = {
        **landmarks,
        "coverage": coverage,
        "distance": SimArray(distance, "kpc"),
        "offset": SimArray(offset, "kpc"),
        "alignment": alignment,
        "reversed": reversed_,
        "mutual": mutual,
    }
    out: dict[str, Any] = {
        "match": forward_match,
        "candidate_count": np.bincount(x[eligible], minlength=len(lc)),
        "pairs": {"reference": x, "target": y, "eligible": eligible, **detail},
        "tolerance": SimArray(tol, "kpc"),
        "spacing": SimArray(step, "kpc"),
        "landmark_tolerance": None if landmark is None else SimArray(landmark, "kpc"),
        "min_coverage": coverage_cut,
        "min_alignment": angle_cut,
    }
    for name, value in detail.items():
        arr = np.full((len(lc), *value.shape[1:]), False if value.dtype.kind == "b" else np.nan)
        arr[found] = np.asarray(value)[chosen[found]]
        out[name] = SimArray(arr, value.units) if isinstance(value, SimArray) else arr
    return out
