"""Shared implementation of membership, weighting and abstention for stellar estimators.

Measurement and history code both use this contract. The high-level entry
points are StellarFeatures.decompose and StellarDecomposition.
"""

from typing import Any

import numpy as np
from scipy.special import xlogy

from pynbodyext.kernels._stellar_histograms import disk_cut, histogram_options, reflect
from pynbodyext.kernels._stellar_mixture import COORDINATES as COORDINATES, fit_mixture, mixture_options, posterior
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import integer_ids, scalar_in_units

FIXED = ("gmm", "circularity", "poles")


def _cone_options(options: dict[str, Any]) -> dict[str, float]:
    if set(options) - {"cone_angle", "min_j"}:
        raise ValueError("poles accepts only cone_angle and min_j.")
    angle = scalar_in_units(options.get("cone_angle", 30.0), "deg", "cone_angle")
    floor = scalar_in_units(options.get("min_j", 0.05), None, "min_j")
    if not 0 < angle < 90 or floor < 0:
        raise ValueError("Use 0 < cone_angle < 90 degrees and min_j >= 0.")
    return {"cone_angle": angle, "min_j": floor}


def _probability_cut(value: float) -> float:
    threshold = scalar_in_units(value, None, "min_probability")
    if not 0 <= threshold <= 1:
        raise ValueError("min_probability must be in [0, 1].")
    return threshold


def settings(
    method: str, n_components: int | None, seed: int, min_probability: float, options: dict[str, Any]
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Validate options even for empty epochs."""
    as_integer(seed, "seed", 0)
    _probability_cut(min_probability)
    if method != "gmm" and n_components is not None:
        raise ValueError("n_components applies only to gmm.")
    options = options.copy()
    limit = options.pop("ratio_limit", 1.5 if method == "zana" else None)
    if limit is not None:
        limit = scalar_in_units(limit, None, "ratio_limit")
        if limit <= 0:
            raise ValueError("ratio_limit must be positive or None.")
    names: tuple[str, ...]
    if method == "gmm":
        config = mixture_options(n_components, **options)
        names = ("bulge", "halo", "warm_disk", "cold_disk")
        if config["counter_cut"] is not None:
            names += ("counter_disk",)
    elif method == "circularity":
        if set(options) - {"disk_cut"}:
            raise ValueError("circularity accepts only disk_cut.")
        config = {"disk_cut": disk_cut(options.get("disk_cut", 0.7))}
        names = ("spheroid", "disk", "counter_disk")
    elif method == "poles":
        config = _cone_options(options)
        names = ("off_axis", "aligned", "opposite", "low_j")
    elif method in ("abadi", "jehistogram", "zana"):
        config = histogram_options(method, **options)
        names = (
            ("bulge", "halo", "thin_disk", "pseudo_bulge", "thick_disk") if method == "zana" else ("spheroid", "disk")
        )
    else:
        raise ValueError("method must be gmm, circularity, poles, abadi, jehistogram or zana.")
    config["ratio_limit"] = limit
    return names, config


def in_domain(x: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Apply estimator-specific range cuts without modifying the measured features."""
    limit = config.get("ratio_limit")
    if limit is None:
        return np.ones(len(x), dtype=bool)
    return (np.abs(x[:, 0]) < limit) & (x[:, 1] < limit)


def _weights(weight: Any, mass: np.ndarray) -> tuple[str, np.ndarray]:
    if isinstance(weight, str):
        if weight == "number":
            return weight, np.ones(len(mass))
        if weight == "mass":
            return weight, mass
        raise ValueError("Use number, mass or one nonnegative weight per target.")
    raw = np.asarray(weight)
    if raw.dtype.kind not in "iuf" or np.ma.is_masked(weight) or raw.shape != mass.shape:
        raise ValueError("Supply one real weight per target.")
    values = raw.astype(float, copy=True)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isfinite(values.sum()):
        raise ValueError("Weights must be finite and nonnegative with a finite total.")
    return "custom", values


def coordinates(features: dict[str, Any]) -> np.ndarray:
    """Validate measured coordinates before fitting or applying a stored model."""
    n = len(integer_ids(features["ids"], "ids", unique=True))
    valid = np.asarray(features["valid"])
    if valid.shape != (n,) or valid.dtype.kind != "b" or np.ma.is_masked(features["valid"]):
        raise ValueError("Expected Boolean stellar validity.")
    result = np.empty((n, 3))
    for i, name in enumerate(COORDINATES):
        values = np.asarray(features[name])
        if values.shape != (n,) or values.dtype.kind not in "fiu" or np.ma.is_masked(features[name]):
            raise ValueError(f"Expected a real stellar {name} vector.")
        result[:, i] = values
    x = result[valid]
    if not np.isfinite(x).all() or (x[:, 1] < 0).any() or (x[:, 2] >= 0).any():
        raise ValueError("Valid stellar features require finite bound coordinates and nonnegative jp/jc.")
    return result


def predict(
    method: str, x: np.ndarray, names: tuple[str, ...], config: dict[str, Any], model: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a fixed decision function to an independent feature matrix."""
    p = np.zeros((len(x), len(names)))
    if method == "poles":
        length = np.hypot(x[:, 0], x[:, 1])
        edge = length * np.cos(np.deg2rad(config["cone_angle"]))
        labels = np.where(x[:, 0] >= edge, 1, np.where(x[:, 0] <= -edge, 2, 0))
        labels[length <= config["min_j"]] = 3
        p[np.arange(len(x)), labels] = 1.0
        return p, labels, np.empty((len(x), 0))
    if method == "circularity":
        cut = config["disk_cut"]
        labels = np.where(x[:, 0] > cut, 1, np.where(x[:, 0] < -cut, 2, 0))
        p[np.arange(len(x)), labels] = 1.0
        return p, labels, np.empty((len(x), 0))
    if method != "gmm":
        raise ValueError("Reflected quotas depend on the comparison sample.")
    cluster = posterior(x, model, config)
    for k, group in enumerate(model["groups"]):
        p[:, group] += cluster[:, k]
    p /= p.sum(axis=1, keepdims=True)
    return p, p.argmax(axis=1), cluster


def _agreement(
    models: list[dict[str, Any]],
    search: dict[str, Any],
    x: np.ndarray,
    hard: np.ndarray,
    names: tuple[str, ...],
    config: dict[str, Any],
    rows: np.ndarray,
    n: int,
) -> None:
    """Compare physical MAP assignments before rejection, including stars outside the fitting sample."""
    if len(models) < 2:
        search.update(restart_agreement=None, restart_disagreement=None)
        return
    changed = np.zeros(len(x), dtype=int)
    fractions = np.zeros(len(models))
    batch = config["batch_size"]
    for k, model in enumerate(models):
        if k == search["winner"]:
            continue
        for start in range(0, len(x), batch):
            sl = slice(start, start + batch)
            labels = predict("gmm", x[sl], names, config, model)[1]
            different = labels != hard[sl]
            changed[sl] += different
            fractions[k] += different.sum()
    agreement = np.full(n, np.nan)
    agreement[rows] = (len(models) - changed) / len(models)
    search.update(restart_agreement=agreement, restart_disagreement=fractions / len(x))


def _mixture_warnings(model: dict[str, Any], search: dict[str, Any], config: dict[str, Any]) -> list[str]:
    warnings = []
    if search["criterion"] == "limited_bic":
        warnings.append("limited_bic")
    if not np.all(search["restart_converged"]):
        warnings.append("incomplete_search")
    if search["restart_disagreement"] is not None and np.max(search["restart_disagreement"]) > 0.1:
        warnings.append("initialization_sensitive")
    if not model["converged"]:
        warnings.append("not_converged")
    if model["priors"].min() * search["effective_count"] < len(config["columns"]) + 1:
        warnings.append("sparse_cluster")
    return warnings


def _mass(features: dict[str, Any], n: int) -> np.ndarray:
    mass = np.asarray(features["mass"].in_units("Msol"), dtype=float)
    if mass.shape != (n,) or (mass < 0).any() or not np.isfinite(mass.sum()) or np.ma.is_masked(features["mass"]):
        raise ValueError("Supply one nonnegative mass per star with finite total.")
    return mass


def _membership(
    valid: np.ndarray,
    names: tuple[str, ...],
    rows: np.ndarray,
    p: np.ndarray,
    hard: np.ndarray,
    cluster: np.ndarray,
    min_probability: float,
    *,
    custom: bool = False,
) -> dict[str, Any]:
    """Restore observed order and retain every invalid or rejected row."""
    n = len(valid)
    threshold = _probability_cut(min_probability)
    labels = np.full(n, -1, dtype=np.int32)
    probabilities = np.zeros((n, len(names)))
    assigned = np.full(n, np.nan)
    entropy = np.full(n, np.nan)
    cluster_labels = np.full(n, -1, dtype=np.int32)
    cluster_probabilities = np.zeros((n, cluster.shape[1]))
    if cluster.shape[1]:
        cluster_probabilities[rows] = cluster
        cluster_labels[rows] = cluster.argmax(axis=1)
    probabilities[rows] = p
    assigned[rows] = p[np.arange(len(rows)), hard]
    entropy[rows] = -xlogy(p, p).sum(axis=1)
    labels[rows] = np.where(assigned[rows] >= threshold, hard, -1)
    status = np.where(valid, 4 if custom else 2, 1).astype(np.int8)
    status[rows] = np.where(labels[rows] >= 0, 0, 3)
    return {
        "names": names,
        "min_probability": threshold,
        "labels": labels,
        "probabilities": probabilities,
        "assigned_probability": assigned,
        "entropy": entropy,
        "cluster_labels": cluster_labels,
        "cluster_probabilities": cluster_probabilities,
        "status": status,
        "statuses": ("classified", "invalid_features", "zero_weight", "low_probability", "no_proposal", "ratio_limit"),
    }


def validate_labels(labels: np.ndarray, p: np.ndarray, n: int, size: int) -> None:
    """Check physical or statistical label indices and normalized or absent proposals."""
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


def validate_names(names: tuple[str, ...]) -> None:
    """Reserve the abstention channel and keep component identity unambiguous."""
    if (
        not isinstance(names, tuple)
        or not names
        or not all(isinstance(s, str) and s.strip() == s and s for s in names)
        or len(names) != len(set(names))
        or "unclassified" in names
    ):
        raise ValueError("Expected distinct component names excluding unclassified.")


def custom_membership(
    features: dict[str, Any], names: tuple[str, ...], probabilities: Any, rule: str, min_probability: float
) -> dict[str, Any]:
    """Import a portable, named probability rule without registering any executable object."""
    validate_names(names)
    if not isinstance(rule, str) or not rule.strip():
        raise ValueError("Supply a nonempty rule identifier.")
    n = len(coordinates(features))
    _mass(features, n)
    p = np.asarray(probabilities)
    if p.shape != (n, len(names)) or p.dtype.kind not in "iuf" or np.ma.is_masked(probabilities):
        raise ValueError("Supply a real probability matrix with shape (stars, components).")
    p = p.astype(float, copy=True)
    sums = p.sum(axis=1)
    if not np.isfinite(p).all() or (p < 0).any() or not np.all((sums == 0) | np.isclose(sums, 1, rtol=0, atol=1e-7)):
        raise ValueError("Nonnegative membership probabilities must sum to one or zero.")
    if (sums[~features["valid"]] != 0).any():
        raise ValueError("Invalid stars cannot carry membership.")
    rows = np.flatnonzero(sums)
    p = p[rows] / sums[rows, None]
    return {
        "method": "custom",
        "settings": {"rule": rule},
        "weighting": "external",
        "custom_weight": None,
        "seed": None,
        "model": {},
        "search": {},
        "warnings": tuple(features["warnings"]) + (() if len(rows) else ("no_eligible_stars",)),
        **_membership(
            features["valid"], names, rows, p, p.argmax(axis=1), np.empty((len(rows), 0)), min_probability, custom=True
        ),
    }


def classify(
    features: dict[str, Any],
    method: str,
    n_components: int | None,
    weight: Any,
    seed: int,
    min_probability: float,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Fit in exact ID order and apply common probability and abstention rules."""
    names, config = settings(method, n_components, seed, min_probability, options)
    data = coordinates(features)
    weighting, w = _weights(weight, _mass(features, len(data)))
    positive = features["valid"] & (w > 0)
    excluded = positive & ~in_domain(data, config)
    rows = np.flatnonzero(positive & ~excluded)
    rows = rows[np.argsort(features["ids"][rows])]
    x = data[rows]
    warnings = list(features["warnings"])
    if excluded.any():
        warnings.append("ratio_limit")
    model: dict[str, Any] = {}
    search: dict[str, Any] = {}
    cluster = np.empty((len(rows), 0))
    if not len(x):
        warnings.append("no_eligible_stars")
        p, hard = np.empty((0, len(names))), np.array([], dtype=int)
    elif method in FIXED:
        if method == "gmm":
            models, search = fit_mixture(x, w[rows], seed, config)
            model = models[search["winner"]]
            if "sample" in search:
                search["fit_ids"] = features["ids"][rows[search.pop("sample")]]
                warnings.append("subsampled_fit")
        p, hard, cluster = predict(method, x, names, config, model)
        if method == "gmm":
            _agreement(models, search, x, hard, names, config, rows, len(data))
            warnings.extend(_mixture_warnings(model, search, config))
    else:
        p, hard, model = reflect(method, x, w[rows], seed, config)
        if model["unmatched_weight"] > 0:
            warnings.append("unmatched_retrograde")
        if method == "zana" and model["energy_cut"] is None:
            warnings.append("no_energy_split")
    membership = _membership(features["valid"], names, rows, p, hard, cluster, min_probability)
    membership["status"][excluded] = 5
    return {
        "method": method,
        "settings": config,
        "weighting": weighting,
        "custom_weight": w if weighting == "custom" else None,
        "seed": seed,
        "model": model,
        "search": search,
        "warnings": tuple(warnings),
        **membership,
    }
