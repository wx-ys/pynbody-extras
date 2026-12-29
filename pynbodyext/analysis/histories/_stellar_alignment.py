"""Validate detached stellar memberships and align their statistical and physical labels."""

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from pynbodyext.analysis.stellar import StellarComponents, StellarFeatures
from pynbodyext.kernels.stellar_classification import (
    COORDINATES,
    FIXED,
    coordinates,
    in_domain,
    predict,
    validate_names,
)
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import integer_ids, match_ids, scalar_in_units

STATES = ("stable", "unclassified", "reclassified", "candidate", "confirmed", "ambiguous")


def _check_labels(labels: np.ndarray, p: np.ndarray, n: int, size: int) -> None:
    if (
        not isinstance(labels, np.ndarray)
        or labels.shape != (n,)
        or labels.dtype.kind != "i"
        or (labels < -1).any()
        or (labels >= size).any()
        or np.ma.is_masked(labels)
    ):
        raise ValueError("Invalid stellar labels.")
    if (
        not isinstance(p, np.ndarray)
        or p.shape != (n, size)
        or p.dtype.kind != "f"
        or np.ma.is_masked(p)
        or not np.isfinite(p).all()
        or (p < 0).any()
    ):
        raise ValueError("Invalid membership probabilities.")
    total = p.sum(axis=1)
    if not np.all((total == 0) | np.isclose(total, 1.0, rtol=0.0, atol=1e-10)):
        raise ValueError("Membership probabilities must sum to one or zero.")
    assigned = np.flatnonzero(labels != -1)
    if (p[assigned, labels[assigned]] <= 0).any():
        raise ValueError("Assigned labels require nonzero membership.")


def _check_mixture(result: StellarComponents, proposed: np.ndarray) -> None:
    """Check parameters used for prediction and the link from responsibilities to components."""
    model = result.model
    k = as_integer(model.get("n_components"), "n_components")
    columns = result.settings.get("columns")
    if (
        not isinstance(columns, tuple)
        or not columns
        or len(set(columns)) != len(columns)
        or not set(columns) <= set(COORDINATES)
    ):
        raise ValueError("Invalid fitted coordinates.")
    d = len(columns)
    for key, shape in (("means", (k, d)), ("covariance", (k, d, d)), ("priors", (k,)), ("groups", (k,))):
        values = np.asarray(model.get(key))
        if (
            not isinstance(model.get(key), np.ndarray)
            or values.shape != shape
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or np.ma.is_masked(model[key])
        ):
            raise ValueError(f"Invalid mixture {key}.")
    groups, priors, covariance = model["groups"], model["priors"], model["covariance"]
    if groups.dtype.kind not in "iu" or (groups < 0).any() or (groups >= len(result.names)).any():
        raise ValueError("Invalid mixture group mapping.")
    if (priors <= 0).any() or not np.isclose(priors.sum(), 1.0, rtol=0, atol=1e-10):
        raise ValueError("Invalid mixture priors.")
    if not np.allclose(covariance, covariance.swapaxes(1, 2)) or (np.linalg.eigvalsh(covariance) <= 0).any():
        raise ValueError("Expected positive definite covariance matrices.")
    post = result.cluster_probabilities
    if not np.array_equal(result.cluster_labels >= 0, proposed):
        raise ValueError("Missing or unsolicited cluster membership.")
    for c in range(len(result.names)):
        summed = np.zeros(len(post))
        for idx in np.flatnonzero(groups == c):
            summed += post[:, idx]
        if not np.allclose(result.probabilities[:, c], summed, rtol=0, atol=1e-10):
            raise ValueError("Cluster probabilities disagree with physical group membership.")


def _check_agreement(result: StellarComponents, proposed: np.ndarray) -> None:
    """Keep absent diagnostics separate from unanimous decisions on eligible rows."""
    starts = as_integer(result.settings["restarts"], "restarts")
    agreement = result.search.get("restart_agreement")
    fractions = result.search.get("restart_disagreement")
    if starts == 1 and agreement is None and fractions is None:
        return
    winner = as_integer(result.search.get("winner"), "winner", 0)
    if (
        starts < 2
        or winner >= starts
        or not isinstance(agreement, np.ndarray)
        or agreement.shape != proposed.shape
        or agreement.dtype.kind != "f"
        or np.ma.is_masked(agreement)
        or not np.isnan(agreement[~proposed]).all()
        or not isinstance(fractions, np.ndarray)
        or fractions.shape != (starts,)
        or fractions.dtype.kind != "f"
        or np.ma.is_masked(fractions)
        or fractions[winner] != 0
        or not ((fractions >= 0) & (fractions <= 1)).all()
    ):
        raise ValueError("Invalid mixture restart diagnostics.")
    scores = agreement[proposed]
    if (
        not ((scores >= 1 / starts) & (scores <= 1)).all()
        or not np.allclose(scores * starts, np.rint(scores * starts), rtol=0, atol=1e-10)
        or not np.isclose(scores.mean() + fractions.mean(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Inconsistent mixture restart agreement.")


def _check_predictions(result: StellarComponents, x: np.ndarray, proposed: np.ndarray) -> None:
    """Replay fixed decisions in blocks before using them as evidence for a change."""
    rows = np.flatnonzero(proposed)
    for start in range(0, len(rows), 8192):
        idx = rows[start : start + 8192]
        p, _, clusters = predict(result.method, x[idx], result.names, result.settings, result.model)
        if (
            not in_domain(x[idx], result.settings).all()
            or not np.allclose(p, result.probabilities[idx], atol=1e-10, rtol=1e-9)
            or not np.allclose(p.max(axis=1), result.assigned_probability[idx], atol=1e-10, rtol=1e-9)
        ):
            raise ValueError("Stored stellar decisions cannot be reproduced from the features and model.")
        if clusters.shape[1]:
            chosen = clusters[np.arange(len(idx)), result.cluster_labels[idx]]
            if not np.allclose(clusters, result.cluster_probabilities[idx], atol=1e-10, rtol=1e-9) or not np.allclose(
                chosen, clusters.max(axis=1), atol=1e-10, rtol=1e-9
            ):
                raise ValueError("Stored cluster assignments cannot be reproduced from the mixture.")


def _check_proposals(result: StellarComponents, x: np.ndarray) -> None:
    n = len(x)
    threshold = scalar_in_units(result.min_probability, None, "min_probability")
    score = np.asarray(result.assigned_probability)
    proposed = result.probabilities.sum(axis=1) > 0
    if (
        not 0 <= threshold <= 1
        or score.shape != (n,)
        or score.dtype.kind != "f"
        or np.ma.is_masked(result.assigned_probability)
        or not np.isnan(score[~proposed]).all()
        or not np.isfinite(score[proposed]).all()
        or (score[proposed] <= 0).any()
        or (score[proposed] > 1 + 1e-10).any()
    ):
        raise ValueError("Invalid stellar assignment confidence.")
    rows = np.flatnonzero(result.labels >= 0)
    if not np.array_equal(score >= threshold, result.labels >= 0) or not np.allclose(
        score[rows], result.probabilities[rows, result.labels[rows]], rtol=0, atol=1e-10
    ):
        raise ValueError("Labels disagree with their assigned probabilities.")
    if result.method == "gmm" and (result.model or proposed.any()):
        if not proposed.any():
            raise ValueError("A fitted mixture requires eligible stars.")
        _check_mixture(result, proposed)
        _check_agreement(result, proposed)
    elif result.cluster_probabilities.shape[1]:
        raise ValueError("Unexpected statistical cluster columns.")
    if result.method in FIXED:
        _check_predictions(result, x, proposed)


def validate(result: Any) -> None:
    """Treat a decoded measurement as data, checking identity, mass and row alignment."""
    if not isinstance(result, StellarComponents) or not isinstance(result.get("features"), StellarFeatures):
        raise TypeError("A StellarComponents result is required at every measured epoch.")
    f = result.features
    x = coordinates(f)
    n = len(x)
    if not isinstance(f.id_field, str) or not f.id_field.strip():
        raise ValueError("A common particle ID field is required.")
    if not hasattr(f.mass, "in_units"):
        raise ValueError("Stellar masses require physical units.")
    m = np.asarray(f.mass.in_units("Msol"))
    if m.shape != (n,) or np.ma.is_masked(f.mass) or not np.isfinite(m.sum(dtype=float)) or (m < 0).any():
        raise ValueError("Invalid stellar mass column.")
    names = result.names
    validate_names(names)
    _check_labels(result.labels, result.probabilities, n, len(names))
    _check_labels(result.cluster_labels, result.cluster_probabilities, n, result.model.get("n_components", 0))
    _check_proposals(result, x)
    if (result.probabilities[~f.valid] != 0).any() or (result.cluster_labels[~f.valid] != -1).any():
        raise ValueError("Invalid stars cannot carry membership.")
    axis = np.asarray(f.axis)
    if axis.shape != (3,) or (
        not np.isclose(np.linalg.norm(axis), 1.0) and (f.valid.any() or not np.isnan(axis).all())
    ):
        raise ValueError("Invalid stellar reference axis.")


def mapped_labels(result: StellarComponents, names: tuple[str, ...]) -> np.ndarray:
    """Map the negative abstention code to the final budget column."""
    lookup = np.array([names.index(name) for name in (*result.names, "unclassified")], dtype=np.int32)
    return lookup[result.labels]


def clusters(
    left: StellarComponents, right: StellarComponents, i: np.ndarray, j: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maximize shared hard-cluster mass, flagging splits, mergers and ties."""
    a, b = left.cluster_labels[i], right.cluster_labels[j]
    shape = (left.cluster_probabilities.shape[1], right.cluster_probabilities.shape[1])
    overlap = np.zeros(shape)
    keep = (a >= 0) & (b >= 0)
    np.add.at(overlap, (a[keep], b[keep]), weight[keep])
    match = np.full(shape[0], -1, dtype=int)
    ambiguous = np.ones(shape[0], dtype=bool)
    for row, col in zip(*linear_sum_assignment(overlap, maximize=True), strict=True):
        shared = overlap[row, col]
        if shared > 0:
            match[row] = col
            # Require a strict majority at both ends for an unambiguous match.
            ambiguous[row] = 2 * shared <= max(overlap[row].sum(), overlap[:, col].sum())
    return overlap, match, ambiguous


def _reference(left: StellarComponents, right: StellarComponents, j: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Hold the earlier classifier fixed while changing only the measured feature vector."""
    frozen = np.full(len(j), -1, dtype=np.int32)
    if left.method not in FIXED or (left.method == "gmm" and not left.model):
        return frozen
    matrix = coordinates(right.features)
    rows = np.flatnonzero((right.features.valid & in_domain(matrix, left.settings))[j])
    x = matrix[j[rows]]
    p, labels, _ = predict(left.method, x, left.names, left.settings, left.model)
    accepted = p[np.arange(len(rows)), labels] >= left.min_probability
    lookup = np.array([names.index(name) for name in left.names])
    frozen[rows[accepted]] = lookup[labels[accepted]]
    return frozen


def distinguish(
    left: StellarComponents,
    right: StellarComponents,
    i: np.ndarray,
    j: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    names: tuple[str, ...],
    *,
    same_epoch: bool,
    confirmed: Any,
    max_axis_tilt: float,
) -> dict[str, Any]:
    """Partition observed label changes without inferring transport from classification alone."""
    unclassified = len(names) - 1
    shared = right.ids[j]
    state = np.zeros(len(i), dtype=np.int8)
    state[(a == unclassified) | (b == unclassified)] = 1
    changed = (a != b) & (state == 0)
    axis_cosine = float(np.clip(np.dot(left.features.axis, right.features.axis), -1, 1))
    aligned = axis_cosine > 0 and axis_cosine >= np.cos(np.deg2rad(max_axis_tilt)) - 1e-14
    warnings = []
    frozen = np.full(len(j), -1, dtype=np.int32)
    if same_epoch:
        state[changed] = 2
    else:
        state[changed] = 5
        if left.method != right.method:
            warnings.append("method_changed")
        if not axis_cosine > 0:
            warnings.append("incompatible_axes")
        elif not aligned:
            warnings.append("axis_tilt")
        if left.method == right.method and aligned:
            frozen = _reference(left, right, j, names)
            if left.method in FIXED:
                state[changed & (frozen == a)] = 2
                state[changed & (frozen == b)] = 3
            else:
                warnings.append("sample_dependent_assignment")
                same = np.all(coordinates(left.features)[i] == coordinates(right.features)[j], axis=1)
                state[changed & same] = 2
    if confirmed is not None:
        ids = integer_ids(confirmed, "confirmed_transfers", unique=True)
        matched, selected = match_ids(shared, confirmed)
        if len(selected) != len(ids) or not np.all(changed[matched]) or (state[matched] == 2).any():
            raise ValueError("Confirmed transfers require a changed, classified shared ID without a pure refit change.")
        state[matched] = 4
    earlier = left.search.get("restart_agreement")
    later = right.search.get("restart_agreement")
    agreement = None
    if left.method == right.method == "gmm" and earlier is not None and later is not None:
        agreement = np.minimum(earlier[i], later[j])
    return {
        "shared_ids": shared,
        "restart_agreement": agreement,
        "state": state,
        "states": STATES,
        "axis_cosine": axis_cosine,
        "max_axis_tilt": max_axis_tilt,
        "frozen_labels": frozen,
        "warnings": tuple(warnings),
    }
