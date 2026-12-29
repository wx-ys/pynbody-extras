"""Identifiability, coverage and assumption sensitivity of discrete orbit solutions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray
from scipy import sparse

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.kernels.orbit_units import physical
from pynbodyext.kernels.orbit_weights import stack

from .storage import OrbitStorage, signature

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .constraints import OrbitConstraint
    from .fit import WeightFit


def _pair_cosines(design: np.ndarray) -> dict[str, Any]:
    """Find near-parallel or antiparallel constraints on distinct columns."""
    lengths = np.linalg.norm(design, axis=0)
    scaled = np.divide(design, lengths, where=lengths > 0, out=np.zeros_like(design))
    gram = np.triu(scaled.T @ scaled, 1)
    pairs = np.argwhere(np.abs(gram) >= 0.999)
    order = np.argsort(-np.abs(gram[tuple(pairs.T)]), kind="stable")[:50]
    return {
        "max_abs_cosine": float(np.abs(gram).max(initial=0)),
        "correlated_count": len(pairs),
        "correlated_pairs": pairs[order],
        "cosines": gram[tuple(pairs[order].T)],
    }


def identifiability(soft: Any, hard: Any) -> dict[str, Any]:
    """Inspect only data rows, including exact constraints and excluding regularizers.

    Report a dimensional lower bound when a streamed or large design would
    make forming a dense matrix unsafe. Right singular vectors refer to
    independent bundle masses, before the nonnegativity restriction.
    """
    n = soft.shape[1]
    m = soft.shape[0] + hard.shape[0]
    result: dict[str, Any] = {
        "rows": m,
        "columns": n,
        "rank": None,
        "nullity": None,
        "nullity_lower_bound": max(0, n - m),
        "null_space": None,
        "singular_values": None,
        "uncovered": None,
        "weak": None,
        "max_abs_cosine": None,
        "correlated_pairs": None,
    }
    if not sparse.issparse(soft) or not sparse.issparse(hard):
        result["method"] = "streamed_dimension_bound"
        return result
    # Visibility in the soft data alone excludes hard normalization and tied copies.
    if soft.shape[0]:
        # Square and promote indices in bounded blocks. The full data
        # arrays can be much larger than all per-column diagnostics.
        norms = np.zeros(n)
        block = 1_000_000
        for start in range(0, soft.nnz, block):
            part = slice(start, start + block)
            norms += np.bincount(soft.indices[part], weights=soft.data[part] ** 2, minlength=n)
        np.sqrt(norms, out=norms)
        result.update(uncovered=norms == 0, weak=norms <= 1e-6 * norms.max(initial=0), column_norm=norms)
    if m * n > 2_000_000 or min(m, n) > 768:
        result["method"] = "sparse_dimension_bound"
        return result
    values = stack([soft, hard], n).toarray()
    scale = np.linalg.norm(values, axis=1)
    values[scale > 0] /= scale[scale > 0, None]
    if n <= 512:
        _, singular, right = np.linalg.svd(values, full_matrices=m < n)
        result.update(_pair_cosines(values))
    else:
        singular = np.linalg.svd(values, compute_uv=False)
    tol = max(m, n) * np.finfo(float).eps * singular.max(initial=0)
    rank = int(np.count_nonzero(singular > tol))
    result.update(
        method="row_normalized_svd",
        singular_values=singular,
        rank=rank,
        nullity=n - rank,
        nullity_lower_bound=n - rank,
        rank_tolerance=tol,
    )
    if n <= 512:
        result["null_space"] = right[rank:].T.copy()
    return result


class OrbitComparison(OrbitStorage, Measurement):
    """Differences in predictions and orbital populations across modelling choices.

    Notes
    -----
    A comparison can hold a population histogram, a set of feasible bounds
    or measurements from several fits. Each product keeps its own keys.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint, fit_weights
    >>> data = OrbitConstraint([[1.0, 1.0]], [2.0])
    >>> fit = fit_weights(data)
    >>> from pynbodyext.analysis.schwarzschild import compare_fits
    >>> compare_fits(fit, fit).chi2.shape
    (2,)
    """


def distribution(
    fit: WeightFit, radius_edges: Any, circularity_edges: Any, *, coordinate: str = "circularity"
) -> OrbitComparison:
    """Bin fitted mass by radius and circularity without hiding unresolved or outside mass."""
    if coordinate not in ("circularity", "epsilon") or "mean_radius" not in fit:
        raise ValueError("Use a library fit and choose circularity or epsilon.")
    r = SampleAxis(physical(radius_edges, "kpc", "radius_edges"))
    c = SampleAxis(physical(circularity_edges, "1", "circularity_edges"))
    i, ir = r.assign(np.asarray(fit["mean_radius"]))
    j, ic = c.assign(fit[coordinate])
    use = ir & ic
    w = np.asarray(fit["weights"])
    mass = np.bincount(i[use] * c.nbins + j[use], weights=w[use], minlength=r.nbins * c.nbins)
    finite = np.isfinite(fit[coordinate]) & np.isfinite(fit["mean_radius"])
    return OrbitComparison(
        radius_edges=SimArray(r.edges.copy(), "kpc"),
        circularity_edges=c.edges.copy(),
        coordinate=coordinate,
        mass=SimArray(mass.reshape(r.nbins, c.nbins), "Msol"),
        outside=SimArray(w[~use & finite].sum(), "Msol"),
        unresolved=SimArray(w[~finite].sum(), "Msol"),
        total=SimArray(w.sum(), "Msol"),
        fit_signature=fit["signature"],
        signature=signature(fit["signature"], r.edges, c.edges, coordinate),
    )


def compare_fits(*fits: WeightFit, validation: Sequence[OrbitConstraint] = ()) -> OrbitComparison:
    """Compare fit sensitivity without matching unrelated orbit indices.

    Parameters
    ----------
    *fits : WeightFit
        Reference solution followed by alternative regularization, launch
        or integration choices. Compare physical frames and targets first.
    validation : sequence of OrbitConstraint, optional
        Held-out soft equations on common columns for every fit. For new
        libraries, measure the validation matrix separately and use score.

    Returns
    -------
    OrbitComparison
        Family fractions, effective counts, chi squares, changes in mean
        orbital coordinates and, for identical libraries, mass distances.

    Notes
    -----
    Compare chi squares only for the same constraints, units, masks and
    error model. An unclassified mass fraction remains in the denominator.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint, fit_weights
    >>> data = OrbitConstraint([[1.0, 1.0]], [2.0])
    >>> fit = fit_weights(data)
    >>> from pynbodyext.analysis.schwarzschild import compare_fits
    >>> other = fit_weights(data, regularization=1.0)
    >>> assert compare_fits(fit, other).chi2[1] > fit.chi2
    """
    if len(fits) < 2:
        raise ValueError("Compare at least two fits.")
    families = sorted({name for f in fits for name in f.get("family_fractions", {})})
    fractions = np.array([[f.get("family_fractions", {}).get(key, 0.0) for key in families] for f in fits])
    ref = fits[0]
    identities = tuple(f["signature"] for f in fits)
    result = OrbitComparison(
        signatures=identities,
        signature=signature(identities, tuple(c.signature for c in validation)),
        total_mass=SimArray([np.asarray(f["weights"]).sum() for f in fits], "Msol"),
        families=tuple(families),
        fractions=fractions,
        delta_fractions=fractions - fractions[0],
        chi2=np.array([f["chi2"] for f in fits]),
        regularization=np.array([f["regularization"] for f in fits]),
        effective_orbits=np.array([f["effective_orbits"] for f in fits]),
    )
    if validation:
        result["validation_chi2"] = np.asarray([f.score(*validation) for f in fits])
        result["validation_signatures"] = tuple(c.signature for c in validation)
    distance = np.full(len(fits), np.nan)
    for i, f in enumerate(fits):
        if ref["library_signature"] and f["library_signature"] == ref["library_signature"]:
            distance[i] = np.abs(np.asarray(f["weights"]) - np.asarray(ref["weights"])).sum()
    result["mass_l1"] = SimArray(distance, "Msol")
    for key in ("mean_radius", "circularity", "epsilon"):
        if not all(key in f for f in fits):
            continue
        means, represented = [], []
        for f in fits:
            w = np.asarray(f["weights"])
            values = np.asarray(f[key])
            ok = np.isfinite(values)
            den = w[ok].sum()
            means.append(np.average(values[ok], weights=w[ok]) if den else np.nan)
            represented.append(den / w.sum() if w.sum() else np.nan)
        result[key] = SimArray(means, "kpc") if key == "mean_radius" else np.asarray(means)
        result[key + "_coverage"] = np.asarray(represented)
    return result
