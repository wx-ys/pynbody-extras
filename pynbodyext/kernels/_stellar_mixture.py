"""Weighted full-covariance mixtures for low-dimensional stellar feature vectors."""

from typing import Any

import numpy as np

from pynbodyext.kernels import _gaussian_em
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

COORDINATES = ("epsilon", "jp_over_jc", "energy_fraction")


def mixture_options(n_components: int | None, **options: Any) -> dict[str, Any]:
    """Normalize model, search and physical interpretation independently."""
    config: dict[str, Any] = {}
    if n_components is None:
        criterion = options.pop("criterion", "du")
        if criterion not in ("du", "bic"):
            raise ValueError("criterion must be du or bic.")
        lo = as_integer(options.pop("min_components", 2 if criterion == "du" else 1), "min_components")
        hi = as_integer(options.pop("max_components", 15), "max_components")
        if hi < lo:
            raise ValueError("max_components must be at least min_components.")
        config.update(criterion=criterion, min_components=lo, max_components=hi)
        if criterion == "du":
            config["bic_threshold"] = scalar_in_units(options.pop("bic_threshold", 0.1), None, "bic_threshold")
            if config["bic_threshold"] <= 0:
                raise ValueError("bic_threshold must be positive.")
            config["reference_size"] = as_integer(options.pop("reference_size", 5), "reference_size")
            if config["reference_size"] > hi - lo + 1:
                raise ValueError("reference_size exceeds the candidate range.")
    else:
        config["n_components"] = as_integer(n_components, "n_components")
    for key, count_default in (("max_iter", 300), ("restarts", 3), ("batch_size", 8192)):
        config[key] = as_integer(options.pop(key, count_default), key)
    limit = options.pop("fit_limit", None)
    config["fit_limit"] = None if limit is None else as_integer(limit, "fit_limit")
    for key, default in (("tolerance", 1e-4), ("regularization", 1e-6)):
        config[key] = scalar_in_units(options.pop(key, default), None, key)
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    columns = tuple(options.pop("columns", COORDINATES))
    if not columns or len(set(columns)) != len(columns) or any(c not in COORDINATES for c in columns):
        raise ValueError(f"Use distinct columns from {COORDINATES}.")
    config["columns"] = columns
    for key, default in (("warm_cut", 0.5), ("cold_cut", 0.85), ("energy_cut", -0.75)):
        config[key] = scalar_in_units(options.pop(key, default), None, key)
    if not 0 < config["warm_cut"] < config["cold_cut"] <= 1 or config["energy_cut"] >= 0:
        raise ValueError("Require 0 < warm_cut < cold_cut <= 1 and negative energy_cut.")
    counter = options.pop("counter_cut", None)
    if counter is not None:
        counter = scalar_in_units(counter, None, "counter_cut")
        if not -1 <= counter < 0:
            raise ValueError("counter_cut must be in [-1, 0).")
    config["counter_cut"] = counter
    if options:
        raise ValueError(f"Unsupported gmm options: {sorted(options)}")
    return config


def _project(x: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    indices = [COORDINATES.index(name) for name in config["columns"]]
    return np.ascontiguousarray(x[:, indices])


def posterior(x: np.ndarray, model: dict[str, Any], config: dict[str, Any]) -> np.ndarray:
    """Assign all points including stars outside an optional fitting sample."""
    return _gaussian_em.posterior(_project(x, config), model, config["batch_size"])


def _select(
    sizes: np.ndarray, scores: np.ndarray, neff: float, dimensions: int, config: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Compare per-particle BIC with the upper tail, retaining conventional BIC separately."""
    parameters = sizes * (1 + dimensions + dimensions * (dimensions + 1) // 2)
    modified = -2 * scores + parameters * np.log(neff) / neff
    bic = -2 * scores * neff + (parameters - 1) * np.log(neff)
    strategy = config.get("criterion", "fixed")
    result: dict[str, Any] = {
        "sizes": sizes,
        "bic": bic,
        "bic_per_particle": modified,
        "effective_count": neff,
        "log_likelihood": scores,
        "criterion": strategy,
    }
    if strategy == "du":
        if sizes[-1] < config["max_components"]:
            result["criterion"] = "limited_bic"
        else:
            tail = config["reference_size"]
            baseline = float(modified[-tail:].mean())
            delta = modified - baseline
            result.update(reference_bic=baseline, delta_bic=delta)
            return int(np.flatnonzero(delta < config["bic_threshold"])[0]), result
    return int(bic.argmin()), result


def _search(
    x: np.ndarray, w: np.ndarray, sizes: np.ndarray, neff: float, seed: int, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retain all initializations at the selected K for an agreement check."""
    table = _gaussian_em.design(x, config["regularization"])
    models = []
    scores_by_start = np.empty((len(sizes), config["restarts"]))
    converged_by_start = np.empty_like(scores_by_start, dtype=bool)
    iterations_by_start = np.empty_like(scores_by_start, dtype=int)
    for index, k in enumerate(sizes):
        # Changing the candidate range or restart count must not perturb earlier starts at a given K.
        generator = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(int(k),)))
        candidates = []
        for start in range(config["restarts"]):
            fit = _gaussian_em.fit(x, w, table, int(k), generator, config)
            scores_by_start[index, start] = fit["log_likelihood"]
            converged_by_start[index, start] = fit["converged"]
            iterations_by_start[index, start] = fit["iterations"]
            candidates.append(fit)
        models.append(candidates)
    best, search = _select(sizes, scores_by_start.max(axis=1), neff, x.shape[1], config)
    selected = scores_by_start.argmax(axis=1)
    indices = (np.arange(len(sizes)), selected)
    search.update(
        fit_count=len(x),
        restart_scores=scores_by_start,
        restart_converged=converged_by_start,
        restart_iterations=iterations_by_start,
        selected_restarts=selected,
        winner=int(selected[best]),
        converged=converged_by_start[indices],
        iterations=iterations_by_start[indices],
    )
    return models[best], search


def fit_mixture(
    features: np.ndarray, weight: np.ndarray, seed: int, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit reproducible candidate models on exactly the same ID-ordered population."""
    rng = np.random.default_rng(seed)
    limit = config["fit_limit"]
    rows = None
    if limit is not None and len(features) > limit:
        rows = np.sort(rng.choice(len(features), limit, replace=False))
        features, weight = features[rows], weight[rows]
    x = _project(features, config)
    w = weight / weight.max()
    neff = float(w.sum() ** 2 / (w @ w))
    if "n_components" in config:
        k = config["n_components"]
        if k > len(x):
            raise ValueError("n_components exceeds the number of positive-weight fit rows.")
        sizes = np.array([k])
    else:
        hi = min(config["max_components"], max(1, int(neff // (x.shape[1] + 1))))
        if np.all(x == x[0]):
            hi = 1
        sizes = np.arange(min(config["min_components"], hi), hi + 1)
    origin = np.average(x, axis=0, weights=w)
    x -= origin
    models, search = _search(x, w, sizes, neff, seed, config)
    if rows is not None:
        search["sample"] = rows
    for model in models:
        _interpret(model, origin, features, w, config)
    return models, search


def _interpret(
    model: dict[str, Any], origin: np.ndarray, features: np.ndarray, w: np.ndarray, config: dict[str, Any]
) -> None:
    """Restore the original coordinates and apply the same group rules to every start."""
    k = len(model["priors"])
    model["means"] += origin
    means = np.empty((k, len(COORDINATES)))
    if len(config["columns"]) < len(COORDINATES):
        wpost = posterior(features, model, config).T * w
        means[:] = wpost @ features / np.maximum(wpost.sum(axis=1), np.finfo(float).tiny)[:, None]
    # Keep fitted coordinates exact. Posterior moments supply any omitted coordinates.
    for i, column in enumerate(config["columns"]):
        means[:, COORDINATES.index(column)] = model["means"][:, i]
    order = np.lexsort((means[:, 1], means[:, 2], means[:, 0]))
    for key in ("priors", "means", "covariance"):
        model[key] = model[key][order]
    model.update(centers=means[order], n_components=k)
    model["groups"] = group_clusters(model["centers"], config)


def group_clusters(centers: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Map statistical means to candidate structures using configurable cuts."""
    eps, energy = centers[:, 0], centers[:, 2]
    # Bulge, halo, warm disk, cold disk, optional counter-rotating disk.
    labels = np.where(energy <= config["energy_cut"], 0, 1)
    labels[eps >= config["warm_cut"]] = 2
    labels[eps >= config["cold_cut"]] = 3
    if config["counter_cut"] is not None:
        labels[eps <= config["counter_cut"]] = 4
    return labels
